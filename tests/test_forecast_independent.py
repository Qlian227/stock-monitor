"""独立研判不读取普通结论，不接受无引用事实，不用未来行情补过去。"""

from copy import deepcopy

import pytest

from stock_monitor import deep_research
from stock_monitor.ai_structured import Rejected
from stock_monitor.forecast import independent as study
from stock_monitor.research_evidence import Claim


@pytest.fixture
def source():
    facts = {"price": 100, "pct_change_5d": 0, "volume_ratio": 1.5, "ma20": 101}
    return deep_research.Source(
        "abc",
        {k: Claim((k,), str(x)) for k, x in facts.items()},
        "2026-01-21",
        "2026-01-21",
        study=dict(
            version="v1",
            values=facts,
            closed="2026-01-21",
            close=100,
            five=0,
            period=5,
            ordinary={"5": "unclear"},
            cited=["volume_ratio"],
            symbol="600000",
        ),
    )


@pytest.fixture
def path():
    return [[f"2026-01-{day:02d}", 100, 100, 100] for day in range(1, 22)]


def test_path(source, path):
    assert "20.0%" in study.path_facts(source.study, path)["成交"]
    path[-1][-1] = 400
    assert "50.0%" in study.path_facts(source.study, path)["成交"]


@pytest.mark.parametrize("idx,bad", [(0, "2026-01-22"), (1, 102), (2, 0), (3, float("nan"))])
def test_bad_tail(source, path, idx, bad):
    path[-1][idx] = bad
    with pytest.raises(Rejected):
        study.path_facts(source.study, path)


def test_blind_comparison(source, path, monkeypatch):
    monkeypatch.setattr(study, "read_path", lambda meta: path)
    seen = []

    def fake(cfg, usage, stage, schema, instructions, data):
        assert "ordinary" not in str(data) and "cited" not in str(data)
        seen.append(stage)
        if stage == "focus":
            return dict(activity="persistence", refs=["ma20", "volume_ratio", "pct_change_5d"])
        if stage == "research":
            return dict(
                outlook={"5": "down"},
                question="如何判断成交变化背后真正影响后续承接的原因？",
                balance="成交集中让短期换手的解释更有分量，但承接延续仍有可能。",
                thesis="若短期集中换手消化供给，承接延续可能使多数日收盘超过基准且期末收涨。",
                alternative="若换手带来的抛压延续，多数日收盘可能不及基准且期末收跌。",
                gap="还需核实成交的时段分布能否佐证集中换手的解释？",
            )
        return dict(note="材料吻合", checks=dict.fromkeys(study.CHECKS, "ok"))

    monkeypatch.setattr(study, "request", fake)
    audit = {}
    data = study.generate({}, source, {}, lambda _: None, audit)
    assert seen == ["focus", "research", "review"] and study.approved(source, data, audit)
    shown = study.display(source, data)
    assert shown["comparison"][0]["changed"] and shown["new"]
    for key in study.CHECKS:
        bad = deepcopy(audit)
        bad["checks"].pop(key)
        assert not study.approved(source, data, bad)
    changed = deepcopy(data)
    changed["study"]["outlook"]["5"] = "up"
    assert not study.approved(source, changed, audit)
    for word in ("买入", "13元", "龙虎榜", "高于"):
        bad = deepcopy(data)
        bad["study"]["thesis"] += word
        with pytest.raises(Rejected):
            study.approved(source, bad, audit)


def test_paired():
    def pair(a, b, change):
        return dict(strategy_version="v1", outlook={"5": a}, t5_pct=change), {"5": b}

    (row,) = study.compare(
        [
            pair("up", "down", -1),
            pair("up", "unclear", 2),
            pair("down", "up", -2),
            pair("unclear", "up", None),
            pair("unclear", "down", 0),
        ]
    )
    assert (row["total"], row["mature"], row["both"]) == (5, 4, 2)
    assert (row["fixed"], row["lost"]) == (1, 1)
    assert (row["base_hits"], row["deep_hits"]) == (2, 1)
    assert (row["base"], row["deep"]) == (3, 3)


@pytest.mark.parametrize("activity,expected", [("persistence", "甲"), ("participation", "未分出")])
def test_path_condition(activity, expected):
    rows = [(115, 100, 5), (110, 115, 50), (111, 110, 5)]
    assert study.settle(rows, 3, activity) == expected
    assert study.settle(rows, 4, activity) is None
    assert study.settle(rows + [(1, 0, 1)], 4, activity) is None
    assert study.settle([(9, 10, 1)] * 3, 3, activity) == "乙"


@pytest.mark.parametrize(
    "refs", [["ma20", "ma20", "volume_ratio"], ["missing", "ma20", "volume_ratio"], ["ma20", "pct_change_5d"]]
)
def test_invalid_selection(source, refs):
    with pytest.raises(Rejected):
        study.check_focus(source, {"refs": refs}, initial=True)


@pytest.mark.parametrize(
    "fault", ["false_price", "secondary_period", "veto", "extra", "ambiguous", "outside_horizon"]
)
def test_rejected_outputs_are_not_retried(monkeypatch, source, path, fault):
    monkeypatch.setattr(study, "read_path", lambda meta: path)
    stages = []

    def reply(cfg, usage, stage, schema, instructions, data):
        stages.append(stage)
        if stage == "focus":
            assert "outlook" not in schema["properties"]
            outlook = {"5": "down"}
            if fault == "secondary_period":
                return dict(
                    refs=["ma20", "volume_ratio", "pct_change_5d"], activity="persistence", outlook=outlook
                )
            return dict(activity="persistence", refs=["ma20", "volume_ratio", "pct_change_5d"])
        if stage == "research":
            assert "主周期预测" not in str(data)
            assert list(schema["properties"])[-1] == "outlook"
            memo = dict(
                outlook={"5": "down"},
                question="为什么此前交投与价格的位置出现分歧？",
                balance="成交的相对位置有一定辨识力，但不能确定后续需求。",
                thesis="若短期集中换手消化供给，承接延续可能使多数日收盘超过基准且期末收涨。",
                alternative="若换手带来的抛压延续，多数日收盘可能不及基准且期末收跌。",
                gap="还需核实成交的时段分布能否佐证集中换手的解释？",
            )
            if fault == "ambiguous":
                memo["balance"] = "成交信号各有解释，当下无法区分二者，主周期方向仍不明。"
            if fault == "outside_horizon":
                memo["outlook"]["20"] = "up"
            if fault == "false_price":
                memo["question"] = "为什么此前交投活跃却在末日收涨后出现分歧？"
            if fault == "extra":
                memo["ignored"] = "拒绝未知字段"
            return memo
        return dict(note="未通过核验", checks={**dict.fromkeys(study.CHECKS, "ok"), "balance": "conflict"})

    monkeypatch.setattr(study, "request", reply)
    audit = {}
    with pytest.raises(Rejected):
        study.generate({}, source, {}, lambda _: None, audit)
    assert len(stages) == len(set(stages))
    assert "未通过核验" not in str(audit)
    assert stages[-1] == {"veto": "review", "secondary_period": "focus"}.get(fault, "research")


@pytest.mark.parametrize("fault", ["", "number", "veto", "duplicate", "direction", "extra", "infinite"])
def test_reviewer_has_independent_schema(monkeypatch, source, path, fault):
    from decimal import Decimal

    from stock_monitor.forecast import candidate as c

    monkeypatch.setattr(study, "read_path", lambda meta: path)
    packet = dict(n=5, s=source.study["symbol"], d=source.day, close=100)
    monkeypatch.setattr(c, "read_packet", lambda *args: packet)
    monkeypatch.setattr(c, "context", lambda *args: {})
    stages = []

    def fake(cfg, usage, name, schema, system, data):
        stages.append(name)
        assert "ordinary" not in str(data)
        if name == "forecast":
            return dict(
                lead="ma20",
                second="volume_ratio",
                challenge="ma20" if fault == "duplicate" else "pct_change_5d",
                activity="persistence",
                p=Decimal("NaN" if fault == "infinite" else "0.43"),
            )
        if name == "research":
            memo = dict(
                outlook={"5": "up" if fault == "direction" else "down"},
                question="如何判断成交变化背后真正影响后续承接的原因？",
                balance="成交集中让短期换手的解释更有分量，但承接延续仍有可能。",
                thesis="若短期集中换手消化供给，承接延续可能使多数日收盘超过基准且期末收涨。",
                alternative="若换手带来的抛压延续，多数日收盘可能不及基准且期末收跌。",
                gap="还需核实成交的时段分布能否佐证集中换手的解释？",
            )
            if fault == "extra":
                memo["bonus"] = True
            if fault == "number":
                memo["gap"] = "当日是否有13元交易？"
            return memo
        assert name == "review" and "估计及反证" in data
        assert set(schema["properties"]) == {"note", "checks"}
        checks = dict.fromkeys(study.CHECKS, "ok")
        if fault == "veto":
            checks["outlook"] = "conflict"
        return dict(note="核验", checks=checks)

    monkeypatch.setattr(study, "request", fake)
    monkeypatch.setattr(c, "request", fake)
    audit = {}

    def execute():
        return c.study(None, dict(n=5, style="v1"), {}, source, {}, lambda _: None, audit, None)

    if fault:
        with pytest.raises(Rejected):
            execute()
    else:
        report = execute()
        assert stages == ["forecast", "research", "review"] and c.approved(source, report, packet, audit)
        report["estimate"]["p"] = 0.41
        assert not c.approved(source, report, packet, audit)
    assert len(stages) == len(set(stages))
