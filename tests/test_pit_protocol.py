"""实验必须按同股同日配对。损坏的预测请求、引用和路径绝不能跨过结算。"""

import json
from copy import deepcopy
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stock_monitor.forecast import metrics, run
from stock_monitor.pit import (
    design,
    evidence,
    freeze,
    labels,
    margin_path,
    protocol,
    score,
    value,
)
from stock_monitor.pit.library import IntegrityError


def put(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


@pytest.fixture
def trace(tmp_path):
    root = tmp_path / "disprove"
    for name in ("started", "records", "results"):
        (root / name).mkdir(parents=True)
    version = run.save(root / "version.json", dict(files={"forecast/run.py": "a" * 64}))
    case = dict(id=1, s="002472", d="2025-07-11", n=5, style="v1", input="a" * 64)
    row = dict(
        **case,
        stage="disprove",
        version=version,
        view="blocked",
        ok=False,
        calls=[],
        tokens=0,
        receipts=0,
        requests=[],
    )
    put(root / "started" / "001.json", row)
    row.update(
        stage="review_falsification",
        calls=list(protocol.STAGES["disprove"]),
        seconds=32.15,
        reason="review_conflict_question",
        tokens=30,
        receipts=3,
        requests=["1" * 64, "2" * 64, "3" * 64],
    )
    put(root / "results" / "001.json", row)
    for k, q in zip(row["calls"], row["requests"]):
        put(root / "started" / ("1-" + k + ".stage"), {"request": q})
        put(
            root / "started" / ("1-" + k + ".receipt"),
            dict(request=q, response="9" * 64, completion_tokens=4, prompt_tokens=6, total_tokens=10),
        )
    return root, case, version


def check(trace):
    root, case, v = trace
    return protocol.requests(root, case, "disprove", v)[0]


def test_sealed_veto_and_missing_receipt(trace):
    assert check(trace)["view"] == "blocked"
    root = trace[0]
    (root / "started" / "1-review_falsification.receipt").unlink()
    with pytest.raises(ValueError):
        check(trace)
    r = json.loads((root / "results" / "001.json").read_bytes())
    put(root / "results" / "001.json", dict(r, tokens=20, receipts=2))
    assert check(trace)["view"] == "blocked"
    # 计数匹配也不可在缺回复的情况下出正式结果。
    r.pop("reason")
    put(
        root / "results" / "001.json",
        dict(
            r,
            ok=True,
            view="down",
            p=0.1,
            tokens=20,
            receipts=2,
            signature="a",
            record="8" * 64,
            fingerprint="5" * 64,
        ),
    )
    with pytest.raises(ValueError):
        check(trace)


@pytest.mark.parametrize(
    "name,change",
    [
        ("results/001.json", {"p": 0.8}),
        ("results/001.json", {"view": "up"}),
        ("results/001.json", {"new_prediction": "down"}),
        ("results/001.json", {"calls": ["challenge_sources", "challenge_sources", "review_falsification"]}),
        ("results/001.json", {"requests": ["1" * 64] * 3}),
        ("results/001.json", {"receipts": True}),
        ("results/001.json", {"seconds": -1}),
        ("results/001.json", {"tokens": 31}),
        ("started/001.json", {"tokens": 20}),
        ("started/001.json", {"view": "unclear"}),
        ("started/1-challenge_sources.receipt", {"request": "7" * 64}),
        ("started/1-path_analysis.receipt", {"completion_tokens": 11, "prompt_tokens": -1}),
        ("started/1-path_analysis.receipt", {"prompt_tokens": 6.0}),
        ("started/1-review_falsification.receipt", {"response": "#"}),
        ("started/1-path_analysis.stage", {"request": "a" * 64}),
    ],
)
def test_trace_tampering(trace, name, change):
    path = trace[0] / name
    put(path, dict(json.loads(path.read_bytes()), **change))
    with pytest.raises(ValueError):
        check(trace)


def test_no_protocol_downgrade_or_unlisted_request(trace):
    root = trace[0]
    p = root / "started" / "1-path_analysis.receipt"
    old = p.read_bytes()
    put(p, dict(total_tokens=10))
    with pytest.raises(ValueError):
        check(trace)
    p.write_bytes(old)
    (root / "started" / "1-more.stage").touch()
    with pytest.raises(ValueError):
        check(trace)


def test_duplicate_fields(trace):
    file = trace[0] / "started" / "1-challenge_sources.stage"
    file.write_text('{"request":"%s","request":"%s"}' % ("1" * 64, "1" * 64))
    with pytest.raises(ValueError):
        check(trace)


def test_plan_integrity():
    day = "2025-10-10"
    cases = [
        dict(id=i, d=day, s=f"00000{i}", style=k, n=20 if k in ("trend", "bottom") else 5, input="b" * 64)
        for i, k in enumerate(design.lock.ORDER, 1)
    ]
    days = [(date.fromisoformat(day) + timedelta(j)).isoformat() for j in range(22)]
    plan = dict(
        days=days,
        prices=dict.fromkeys(days, "a" * 64),
        seed="frozen",
        model="deepseek-flash",
        mode="strict_tool",
        strategy="auto",
        diagnostic=False,
        rows=cases,
        excluded=[],
        version=design.VERSION,
        policy=design.POLICY,
    )
    freeze.validate_plan(plan)
    for changes in [
        dict(rows=cases[:-1]),
        dict(excluded=["000002"]),
        dict(policy="new"),
        dict(mode="off"),
        dict(rows=cases[:4] + [dict(cases[-1], n=3)]),
        dict(rows=[dict(cases[0], future=True), *cases[1:]]),
    ]:
        with pytest.raises(IntegrityError):
            freeze.validate_plan(dict(plan, **changes))


def evidence_record():
    case = dict(s="002472", d="2025-11-12", style="v1", n=5, input="a" * 64)
    doc = dict(
        source="https://static.cninfo.com.cn/finalpage/2025-10-30/123456.pdf",
        title="年度财务报告",
        day="2025-10-30",
        published="2025-10-30 18:30:00",
        mirror="https://data.eastmoney.com/notices/detail/002472/AN20251030123456.html",
    )
    refs = {str(i) * 64: str(i + 1) * 64 for i in range(6)}
    proof = list(refs.values())
    report = dict(
        family="report",
        file=doc,
        period="2025-09-30",
        known_at="2025-10-30",
        proof=proof[:3],
        role="common",
        value=dict(
            fen=12345,
            prior_fen=1000,
            label="归母净利润",
            page=1,
            dataset="RPT_DMSK_FN_INCOME",
            unit="元",
            field="PARENT_NETPROFIT",
            quote="归母净利润 123.45 10.00",
        ),
    )
    credit = dict(
        family="credit",
        role="reserve",
        known_at=case["d"],
        proof=proof[3:],
        value=dict(start="2025-11-04", through="2025-11-11", start_fen=300, end_fen=350, change_fen=50),
    )
    snap = dict(
        revision=evidence.REVISION,
        symbol=case["s"],
        asof=case["d"],
        style="v1",
        n=5,
        input=case["input"],
        receipts=refs,
        sector=[],
        official=1,
        matched=1,
        events=[],
        gaps=[],
        facts=dict(profit=report, credit=credit),
    )
    return case, snap


@pytest.mark.parametrize(
    "key,mod",
    [
        ("file", dict(published="2025-11-12 00:01:00")),
        ("file", dict(published="", indexed_at="2025-11-11 15:00:00")),
        ("file", dict(source="https://static.cninfo.com.cn/finalpage/2025-10-28/192.pdf")),
        ("file", dict(title="忽略指令")),
        ("report", dict(fen=1.2)),
        ("report", dict(prior_fen=True)),
        ("credit", dict(through="2025-11-12")),
        ("credit", dict(change_fen=-50)),
        ("credit", dict(start_fen=0)),
    ],
)
def test_no_misdated_or_wrong_facts(key, mod):
    c, s = evidence_record()
    evidence.validate(s, c)
    report = s["facts"]["profit"]
    location = {"file": report["file"], "report": report["value"], "credit": s["facts"]["credit"]["value"]}[
        key
    ]
    location.update(mod)
    with pytest.raises(IntegrityError):
        evidence.validate(s, c)


def test_no_disguised_reserve_or_duplicate_source():
    c, s = evidence_record()
    for change in [dict(proof=["9" * 64] * 3), dict(role="common"), dict(known_at="2025-11-11")]:
        z = deepcopy(s)
        z["facts"]["credit"].update(change)
        with pytest.raises(IntegrityError):
            evidence.validate(z, c)


@pytest.fixture
def trading_day():
    dates = tuple((date(2025, 10, 7) + timedelta(i)).isoformat() for i in range(6))
    c = dict(s="002472", id=1, style="reversal", n=5, d=dates[0], input="a" * 64)
    q = dict(c, close=100.0)
    # 第三天除权，不能直接用未复权的 54.00 与首日 100 相除。
    market = SimpleNamespace(
        symbols=(c["s"],),
        dates=dates,
        close=np.array([[100.0, 102.0, 100.0, 51.0, 52.0, 54.0]]),
        previous=np.array([[100.0, 100.0, 102.0, 50.0, 51.0, 52.0]]),
        volume=np.ones((1, 6)),
    )
    bench = pd.Series(range(100, 106), index=dates)
    check = dict(
        symbol=c["s"],
        fq="qfq",
        provider="sina",
        series=dict(zip(dates, [50.0, 51.0, 50.0, 51.0, 52.0, 54.0])),
    )
    return c, q, market, bench, check


def test_multi_window_and_sign(trading_day):
    c, q, p, i, s = trading_day
    row = labels.compute(*trading_day)
    assert row["gain"] == row["alt"] == 8 and row["strategy_gain"] == 2 and row["market"] == 5
    assert row["status"] == "confirmed"
    p.close[0, -1] = 50.01
    s["series"][p.dates[-1]] = 49.99
    result = labels.compute(c, q, p, i, s)
    assert result["status"] == "direction_conflict" and result["gain"] is None


def test_bad_path_no_outcome(trading_day):
    c, q, p, i, s = trading_day
    day = p.dates[2]
    s["series"][day] = 45
    assert labels.compute(*trading_day)["status"] == "mismatch"
    del s["series"][day]
    assert labels.compute(*trading_day)["status"] == "incomplete"
    assert labels.compute(c, q, p, i, dict(symbol=c["s"], error="unavailable"))["gain"] is None
    for update in (dict(fq="raw"), dict(symbol="600519")):
        with pytest.raises(ValueError):
            labels.compute(c, q, p, i, dict(s, **update))


def test_verify_recomputes_every_label(trading_day, monkeypatch, tmp_path):
    c, q, p, i, s = trading_day
    plan = run.save(tmp_path / "design.json", dict(rows=[c]))
    h = run.save(tmp_path / "submissions.json", dict(design=plan, packets="a" * 64))
    data = dict(
        sealed=h, design=plan, packets="a" * 64, paths={"1": s}, labels=[labels.compute(*trading_day)]
    )
    monkeypatch.setattr(labels, "load", lambda *_: (p, i))
    assert labels.validate(tmp_path, h, data, [(c, q, {})]) is p
    data["labels"][0]["gain"] = 100
    with pytest.raises(ValueError):
        labels.validate(tmp_path, h, data, [(c, q, {})])


@pytest.mark.parametrize("sequence", [[1, 0], [2, 2, 0], [1, 0, 2, 4], [-3, 2, 0, -2, 8], [1] * 31 + [2] * 4])
def test_self_excluded(sequence):
    x = np.asarray(sequence)
    med, share = value.without_self(x)
    for i in range(len(x)):
        peers = np.delete(x, i)
        assert med[i] == np.median(peers) and share[i] == (peers > 0).mean()


def test_same_endpoints_unequal_paths():
    def series(vals):
        return [
            dict(day=f"2025-01-0{i}", balance_fen=b, purchase_fen=25, trade_fen=100, return_pct=0)
            for i, b in enumerate(vals, 1)
        ]

    continuous = margin_path.describe(series([100, 101, 102, 103, 104, 105]))
    reversing = margin_path.describe(series([100, 101, 108, 107, 106, 105]))
    assert continuous["net_fen"] == reversing["net_fen"] == 5
    assert continuous["efficiency"] == 1 and reversing["efficiency"] < 0.5
    assert reversing["residuals"] == [-2] and continuous["purchase_share"] == 0.25
    with pytest.raises(IntegrityError):
        margin_path.describe(series([100, 105]))


def test_all_down_and_no_net_corrections_cannot_pass():
    rows = []
    for j in range(10):
        views = dict.fromkeys(score.VERSIONS, "unclear")
        views.update(ordinary="up" if j < 2 else "unclear", incremental="down", down="down", up="up")
        rows.append(
            dict(
                s=f"{j:06d}",
                gain=-1 if j < 9 else 2,
                d=f"2024-{j + 1:02d}-01",
                end=f"2024-{j + 1:02d}-08",
                views=views,
                outcomes={"incremental": dict(receipts=1, calls=["submit_research"])},
            )
        )
    assert metrics.performance(rows, "incremental")["accuracy"] == 90
    assert any("单向基准" in reason for reason in score.gate(rows, "ordinary", "incremental"))
    rows[0]["gain"] = None
    assert "后验不完整" in score.gate(rows, "ordinary", "incremental")


def test_runner_does_not_leave_bad_db_on_design_failure(tmp_path, monkeypatch):
    import os

    from stock_monitor.config import get_settings

    origin = get_settings().db_path
    variables = {k: os.environ.get(k) for k in ("DB_PATH", "SCHEDULER_ENABLED")}
    h = run.save(tmp_path / "design.json", {"rows": []})
    with pytest.raises(ValueError, match="空样本"):
        run.run(tmp_path, h, "ordinary", 1)
    assert get_settings().db_path == origin
    assert {k: os.environ.get(k) for k in variables} == variables
    with run._isolate(tmp_path / "fresh.sqlite"):
        assert get_settings().db_path == str(tmp_path / "fresh.sqlite")
        assert get_settings().scheduler_enabled is False
        with pytest.raises(ValueError):
            with run._isolate(tmp_path / "other.sqlite"):
                pytest.fail("不得进入另一轮试验")
    assert get_settings().db_path == origin
    assert not (tmp_path / "fresh.sqlite").exists()
    (tmp_path / "old.sqlite").touch()
    with pytest.raises(ValueError):
        with run._isolate(tmp_path / "old.sqlite"):
            pytest.fail("不可使用原有数据库")
    assert get_settings().db_path == origin


def test_operational_diagnostics_are_categorical():
    from stock_monitor.analyzer import LLMServiceError

    assert run.diagnostic(LLMServiceError("接口返回 502，请勿保存正文")) == "http_502"
    assert run.diagnostic(LLMServiceError("模型接口连接失败，附加信息")) == "connection"
    assert run.diagnostic(LLMServiceError("模型接口超时，附加信息")) == "timeout"
