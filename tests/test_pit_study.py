"""验证增量分析与深度研判不串样、不读取普通结论、不重复计证，不从被否决的报告中捞出方向。"""

import json
from copy import deepcopy
from decimal import Decimal

import pytest

from stock_monitor import deep_research as core
from stock_monitor.ai_structured import Rejected
from stock_monitor.forecast import independent, run
from stock_monitor.pit import contrast, depth, protocol
from stock_monitor.pit import materials as m
from stock_monitor.research_evidence import Claim


@pytest.fixture
def case(monkeypatch):
    day = "2026-01-21"
    values = {"price": 100.0, "pct_change_1d": 0, "pct_change_5d": 0, "volume_ratio": 1.3}
    meta = dict(
        ordinary={"5": "up"},
        cited=["ma5"],
        closed=day,
        version="v1",
        period=5,
        values=values,
        close=100.0,
        five=0,
        symbol="002472",
    )
    src = core.Source("origin", {k: Claim((k,), str(v)) for k, v in values.items()}, day, day, study=meta)
    path = [[f"2026-01-{i:02d}", 100.0, 100.0, 100.0] for i in range(1, 22)]
    monkeypatch.setattr(independent, "read_path", lambda _: deepcopy(path))
    win = dict(
        own=0,
        mean=1.2,
        breadth=0.6,
        days=40,
        through="2026-01-20",
        matured=0.55,
        cross_section=0.56,
        analog=None,
        analog_n=13,
        analog_dates=7,
    )
    credit = dict(
        family="credit",
        role="reserve",
        known_at=day,
        value=dict(
            start="2026-01-15", through="2026-01-20", start_fen=150000, end_fen=165000, change_fen=15000
        ),
    )
    docs = {
        k: dict(
            family="report",
            role="common",
            known_at="2025-10-30",
            period="2025-09-30",
            file=dict(day="2025-10-30", source="source"),
            value=dict(label=label, fen=v, prior_fen=old),
        )
        for k, label, v, old in (("profit", "归母净利润", 1230, -1300), ("cash", "现金流", 920, 1510))
    }
    facts = dict(docs, credit=credit)
    packet = dict(
        s="002472",
        d=day,
        n=5,
        input="abc",
        close=100.0,
        windows={"5": win},
        breadth_n=5200,
        filings=dict(cash=None, events=[]),
        pit=dict(asof=day, symbol="002472", input="abc", n=5, style="v1", facts=facts),
    )
    return src, packet


def test_same_data_distinct_instruction(case):
    _, p = case
    expected = m.worksheet(p)
    assert expected["程序核算的差异"][0]["差异"] == "归母净利润较表内上年同期差+25.30元"
    assert "3.10元" in expected["程序核算的差异"][-1]["差异"]
    before, sig0 = m.enrich(p, "library", None)
    control, sig1 = m.enrich(p, "computed", expected)
    analysis, sig2 = m.enrich(p, "incremental", expected)
    assert len({sig0, sig1, sig2}) == 3
    assert "程序核算" not in before
    assert control.splitlines()[-1] == analysis.splitlines()[-1]
    assert "credit" not in analysis and "1650.00元" not in control
    assert "融资余额" in m.cards(p, deep=True)["credit"]
    with pytest.raises(Rejected, match="binding"):
        m.enrich(p, "incremental", dict(expected, extra=True))
    p["pit"]["facts"]["cash"]["period"] = "2024-09-30"
    with pytest.raises(Rejected, match="period"):
        m.worksheet(p)


def _provider(monkeypatch, *, edit=None):
    stages = []

    def mock(cfg, usage, name, schema, instructions, data):
        assert name not in stages
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        assert not {"ordinary", "cited", "fingerprint", "future", "gain"} & set(data)
        assert "ordinary" not in json.dumps(data, ensure_ascii=False)
        stages.append(name)
        if name == "challenge_sources":
            res = dict(question="如何结合融资余额的端点差异理解利润与回款的分化？", activity="persistence")
        elif name == "path_analysis":
            assert data["余额对应区间"]["本股同期涨跌百分数"] == 0
            assert data["余额对应区间"]["余额变动百分数"] == 10
            res = dict(
                thesis="若融资余额变化只是结算时差，而利润修复能延续，则支撑可能覆盖多数交易日并带来期末收涨。",
                alternative="若现金流约束持续而利润改善无法重复，则多数交易日可能不及基准并使期末收跌。",
                balance="融资余额只能反映端点差异，利润与回款的分歧仍需核对，暂时方向不明。",
                gap="下期报表中的回款明细与现金流变化能否确认利润改善的持续性？",
                outlook={"5": "unclear"},
                p=Decimal("0.50"),
            )
        elif name == "review_falsification":
            assert data["证据"]["doc_credit"].count("融资余额") == 1
            assert "档案" not in data["档案审读"]
            assert len(set(data["档案审读"]["档案编号"])) == 3
            res = dict.fromkeys(schema["required"], "ok")
            res["note"] = "逐项核实"
        else:
            raise AssertionError(name)
        if edit:
            edit(name, res)
        return res

    monkeypatch.setattr(depth, "request", mock)
    return stages


def test_deep_approval_and_binding(case, monkeypatch):
    src, p = case
    stages = _provider(monkeypatch)
    audit = {}
    report = depth.generate({}, src, p, {}, lambda _: None, audit)
    assert tuple(stages) == protocol.STAGES["disprove"]
    assert depth.approved(src, p, report, audit)
    assert report["study"]["outlook"] == {"5": "unclear"} and report["p"] == 0.5
    wrong = deepcopy(audit)
    wrong["reviewed"] = "forged"
    assert not depth.approved(src, p, report, wrong)
    bad = deepcopy(report)
    bad["p"] = 0.91
    with pytest.raises(Rejected):
        depth.approved(src, p, bad, audit)
    changed = deepcopy(p)
    changed["pit"]["facts"]["credit"]["value"]["start"] = "2026-01-16"
    with pytest.raises(Rejected, match="credit_window"):
        depth.approved(src, changed, report, audit)
    report["rows"][2][1] = 104
    with pytest.raises(Rejected):
        depth.approved(src, p, report, audit)


@pytest.mark.parametrize(
    "stage,key,bad",
    [
        ("challenge_sources", "question", "如何解释利润变化对个股近期表现的含义？"),
        ("challenge_sources", "question", "如何解释融资余额和行业板块的涨跌变化？"),
        ("challenge_sources", "activity", "weekly"),
        ("challenge_sources", "invented", "extra"),
        ("path_analysis", "balance", "融资余额说明主力资金强势进场，现在可以直接买入。"),
        ("path_analysis", "balance", "融资余额依然很强，确定可以支撑板块和同业整体上涨。"),
        (
            "path_analysis",
            "alternative",
            "若融资余额持续变化，建议直接持有等待后续的股价表现和新的公司经营数据。",
        ),
        ("path_analysis", "gap", "后续个股每日成交量及收盘价能否支持该假说？"),
        ("path_analysis", "p", 1.5),
        ("path_analysis", "p", True),
        ("path_analysis", "p", Decimal("NaN")),
        ("path_analysis", "outlook", {"5": "up"}),
        ("review_falsification", "study_thesis", "unsupported"),
        ("review_falsification", "evidence_test", "conflict"),
        ("review_falsification", "novelty", "vague"),
        ("review_falsification", "phantom", "ok"),
        ("review_falsification", "note", ""),
    ],
)
def test_no_retry_and_no_partial_release(case, monkeypatch, stage, key, bad):
    src, p = case

    def edit(name, output):
        if name == stage:
            output[key] = bad

    stages = _provider(monkeypatch, edit=edit)
    audit = {}
    with pytest.raises(Rejected):
        depth.generate({}, src, p, {}, lambda _: None, audit)
    assert stages[-1] == stage and len(stages) == len(set(stages)) and not audit


def test_no_new_information_no_cost(case, monkeypatch):
    src, p = case
    del p["pit"]["facts"]["credit"]
    stages = _provider(monkeypatch)
    with pytest.raises(Rejected, match="no_new_fact"):
        depth.generate({}, src, p, {}, lambda _: None, {})
    assert not stages


def test_no_table_debris_and_no_generic_release():
    for quote in (
        "□适用√不适用报告主要系本期收入变化所致。",
        "利润总额_本报告期不适用主要系调整所致。",
        "收入231,334.11-12,300.23主要系成本变化导致。",
        "公司将及时履行信息披露义务。",
    ):
        assert not contrast.readable(dict(family="issuer", value={"quote": quote}))


def test_private_reply_does_not_leak_into_diagnostics():
    sample = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": "private", "reasoning_content": "private", "tool_calls": []},
            }
        ]
    }
    assert run.response_shape(sample) == {"tool_count": 0, "text": True, "finish": "stop"}
    assert run.diagnostic(run.analyzer.LLMError("证据校验失败，缺少结构化提交 private")) == "missing_call"
    assert run.diagnostic(run.analyzer.LLMError("private")) == "rejected"


def _supplement(packet):
    from stock_monitor.pit import margin_path

    item = packet["pit"]["facts"]["credit"]
    item["proof"] = ["m", "a", "f"]
    records = [
        dict(
            exchange=ord_letter,
            day=f"2026-01-{idx:02d}",
            trade_fen=100_000,
            purchase_fen=1000,
            return_pct=0,
            balance_fen=balance,
        )
        for idx, (ord_letter, balance) in enumerate(
            zip("abcdef", [150000, 170000, 165500, 166000, 164500, 165000]), 15
        )
    ]
    features = margin_path.describe(records)
    return dict(records=records, features=features, receipts={k: k for k in "bcde"}, proof="m")


def test_new_investigation_binds_every_day_and_review(case, monkeypatch):
    src, packet = case
    follow = _supplement(packet)

    def edit(stage, output):
        if stage == "path_analysis":
            output["balance"] = "融资余额的逐日分布表明端点差对单日变化敏感，回款分化仍是限制，暂时方向不明。"
        if stage == "review_falsification":
            assert "followup" in output

    stages = _provider(monkeypatch, edit=edit)
    mock = depth.request

    def verify(cfg, usage, name, schema, rules, context):
        if name == "challenge_sources":
            assert "新增核查" not in context and "逐日核对" not in json.dumps(context, ensure_ascii=False)
        else:
            assert len(context["新增核查"]["逐日"]) == 6
            assert context["新增核查"]["分别移去每个绝对变化最大日后的余额差分"] == [-5000]
        return mock(cfg, usage, name, schema, rules, context)

    monkeypatch.setattr(depth, "request", verify)
    audit = {}
    data = depth.generate({}, src, packet, {}, lambda _: None, audit, followup=follow)
    assert stages == list(protocol.STAGES["investigate"])
    assert depth.approved(src, packet, data, audit, followup=follow)
    assert not depth.approved(src, packet, data, audit)
    assert not depth.approved(src, packet, data, dict(audit, followup="vague"), followup=follow)
    wrong = deepcopy(follow)
    wrong["records"][1]["day"] = "2026-01-14"
    with pytest.raises((Rejected, ValueError)):
        depth.approved(src, packet, data, audit, followup=wrong)
    wrong = deepcopy(follow)
    wrong["features"]["residuals"] = [5000]
    with pytest.raises(Rejected, match="trace_binding"):
        depth.approved(src, packet, data, audit, followup=wrong)


def test_no_new_points_no_calls_or_reuse(case, monkeypatch):
    src, p = case
    stages = _provider(monkeypatch)
    with pytest.raises(Rejected, match="missing_followup"):
        depth.generate({}, src, p, {}, lambda _: None, {}, followup={"missing": "无日级资料"})
    assert stages == []
    follow = _supplement(p)
    with pytest.raises(Rejected, match="no_path_reasoning"):
        depth.generate({}, src, p, {}, lambda _: None, {}, followup=follow)
    assert stages == ["challenge_sources", "path_analysis"]


@pytest.mark.parametrize("key", ["followup", "novelty", "evidence_test", "study_balance"])
def test_every_path_gate_has_veto(case, monkeypatch, key):
    src, p = case

    def edit(stage, output):
        if stage == "path_analysis":
            output["balance"] = "融资余额的逐日分布表明端点差对单日变化敏感，回款分化仍是限制，暂时方向不明。"
        if stage == "review_falsification":
            output[key] = "unsupported"

    stages = _provider(monkeypatch, edit=edit)
    audit = {}
    with pytest.raises(Rejected):
        depth.generate({}, src, p, {}, lambda _: None, audit, followup=_supplement(p))
    assert not audit and len(stages) == 3
