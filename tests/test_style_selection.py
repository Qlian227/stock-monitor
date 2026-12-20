"""自动匹配、指定策略、同日幂等、历史隔离及周期归因共用的边界。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer, db, jobs, scheduler, styles, ai_quality
from stock_monitor.main import app
from stock_monitor.review import evaluator, stats
from stock_monitor.web import routes
from tests.test_bound_submission import _live, _reply, _call
from tests.test_review import hist_from, insert_analysis

DAY = "2026-09-09"


def snapshot(**changes):
    return dict(indicators=dict({
        "date": DAY, "price": 12, "pct_change_1d": 1, "pct_change_5d": 1,
        "pct_change_20d": 1, "up_days_10": 4, "volume_ratio": 1.3,
        "ma5": 11, "ma20": 10, "ma60": 9,
    }, **changes))


@pytest.mark.parametrize(("inputs", "expected", "aligned"), [
    ({"pct_change_1d": 3, "pct_change_20d": 7}, "momentum", True),
    ({"pct_change_1d": -2, "pct_change_5d": -12}, "reversal", False),
    ({"pct_change_5d": -12, "pct_change_20d": -20}, "reversal", True),
    ({"pct_change_1d": -3, "pct_change_5d": -12, "pct_change_20d": -15}, "bottom", True),
    ({"pct_change_20d": 7}, "trend", True),
    ({"pct_change_20d": 7, "ma60": None}, "v1", True),
    ({"pct_change_1d": 4, "volume_ratio": float("nan")}, "v1", True),
])
def test_market_states(inputs, expected, aligned):
    c = styles.classify(snapshot(**inputs), "auto", DAY)
    assert c["selected"] == expected and c["aligned"] is aligned
    assert len(c["checks"]) == 4
    assert "证据目录" in styles.prompt(c)
    json.dumps(c, allow_nan=False)


def test_manual_keeps_conflict_and_holding_does_not_change_selection():
    stock = snapshot(pct_change_1d=4, pct_change_20d=15)
    c = styles.classify(stock, "bottom", DAY)
    assert c["matched"] == "momentum" and c["selected"] == "bottom" and not c["aligned"]
    assert {r["version"] for r in c["checks"] if r["status"] == "符合"} == {"trend", "momentum"}
    stock["holding"] = {"cost": 900}
    assert c == styles.classify(stock, "bottom", DAY)
    assert "条件尚未匹配" in styles.prompt(c)


def test_intraday_volume_and_price_basis():
    stock = snapshot(pct_change_1d=5, volume_ratio=6)
    stock["spot"] = {"price": 12.6, "prev_close": 12, "pct_change": 5}
    c = styles.classify(stock, "auto", "2026-09-10")
    assert c["intraday"] and c["selected"] == "momentum"
    assert "当日量能待收盘" in c["checks"][0]["detail"] and "量比 6" not in styles.prompt(c)
    stock["spot"]["prev_close"] = 6
    assert styles.classify(stock, "auto", "2026-09-10")["selected"] == "v1"


def test_strategy_context_rebuilt_and_missing_field_blocked(tmp_db, monkeypatch):
    snap, raw = _live(monkeypatch)
    snap["strategy_context"] = {"selected": "trend", "state": "伪造"}
    raw.pop("buy_plan")
    seen = []

    def post(url, **kwargs):
        data = kwargs["json"]
        seen.append(data)
        assert "伪造" not in str(data)
        assert "主策略为抄底观察" in str(data)
        if len(seen) == 1:
            return _reply(content="研究假设", finish="stop")
        assert "全部必填" in str(data)
        return _reply(_call("submit_research", raw))

    monkeypatch.setattr(analyzer.httpx, "post", post)
    with pytest.raises(analyzer.LLMError) as exc:
        analyzer.analyze_snapshot(snap, "bottom")
    assert len(seen) == 2
    assert exc.value.diagnostics["missing_fields"] == ["buy_plan"]
    assert exc.value.diagnostics["submissions"] == 1


def test_historical_strict_submission_has_no_live_tools(tmp_db, monkeypatch):
    snap, raw = _live(monkeypatch)
    snap["as_of"] = DAY
    snap["stock"]["spot"]["date"] = DAY
    snap["stock"]["holding"] = {"cost": 50, "qty": 100}
    snap["strategy_context"] = {"selected": "momentum", "state": "外部预填"}
    seen = []

    def post(url, **kwargs):
        data = kwargs["json"]
        seen.append(data)
        assert {t["function"]["name"] for t in data["tools"]} == {"submit_research", "insufficient_evidence"}
        assert "外部预填" not in str(data)
        return _reply(_call("submit_research", raw))

    monkeypatch.setattr(analyzer.httpx, "post", post)
    result = analyzer.analyze_snapshot(snap, "auto")
    assert len(seen) == 1 and result["snapshot"]["tool_calls"] == []
    assert "holding" not in result["snapshot"]["stock"]
    assert result["strategy_version"] == result["snapshot"]["strategy_context"]["selected"]


def test_automatic_today_is_separate_from_manual_trial(tmp_db):
    assert analyzer.default_version() == "auto"
    with db.get_db() as conn:
        conn.execute("insert into watchlist(symbol,name,added_at) values ('600519','研究',?)", (db.now(),))
    for requested, expect in (("bottom", False), ("auto", True)):
        key = insert_analysis(version="bottom", created_at=db.now())
        with db.get_db() as conn:
            conn.execute("update analyses set snapshot=? where id=?", (db.dumps({
                "strategy_context": {"requested": requested, "selected": "bottom", "user_selected": True}
            }), key))
        assert scheduler._analyzed_today("600519") is expect
        assert routes._latest_analysis_map()["600519"]["id"] == key
    assert not db.get_setting(analyzer.DEFAULT_VERSION_KEY)


def test_manual_and_batch_reject_unknown_before_submit(tmp_db, monkeypatch):
    monkeypatch.setattr(jobs, "submit", lambda *a, **k: pytest.fail("should not submit"))
    client = TestClient(app)
    for path in ("600519", "batch"):
        response = client.post("/analyze/" + path, data={"symbols": "600519", "version": "../invalid"},
                               follow_redirects=False)
        assert response.status_code == 303 and "err=" in response.headers["location"]


@pytest.mark.parametrize("path", ["600519", "batch"])
def test_web_strategy_reaches_worker(tmp_db, monkeypatch, path):
    with db.get_db() as conn:
        conn.execute("insert into watchlist(symbol,name,added_at) values ('600519','研究',?)", (db.now(),))
    seen = []
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "offline"})
    monkeypatch.setattr(jobs, "submit", lambda name, task, **kwargs: task())
    monkeypatch.setattr(jobs, "report", lambda **kwargs: None)
    monkeypatch.setattr(jobs, "find_running", lambda *_: False)
    monkeypatch.setattr(jobs, "count_queued", lambda *_: 0)

    def analyze(symbol, **kwargs):
        seen.append((symbol, kwargs))
        return dict(name="研究", decision="hold", confidence=0.6, strategy_version="bottom")

    monkeypatch.setattr(analyzer, "analyze", analyze)
    TestClient(app).post("/analyze/" + path, data={"symbols": "600519", "version": "bottom"}, follow_redirects=False)
    assert seen == [("600519", {"strategy_version": "bottom", "user_selected": True})]
    assert analyzer.default_version() == "auto"


def test_calendar_returns_risk_and_no_future(tmp_db, monkeypatch):
    from stock_monitor.datasource import history

    days = list(hist_from(range(65)).date)
    prices = np.array([[100., 120., 90., 110.] + [120.] * 61])
    previous = np.roll(prices, 1, axis=1)
    panel = SimpleNamespace(dates=days, symbols=("600519",), close=prices, previous=previous)
    monkeypatch.setattr(history, "panel", lambda: panel)
    monkeypatch.setattr(history, "closed_days", lambda: days)
    monkeypatch.setattr(history, "cutoff", lambda: days[-1])
    monkeypatch.setattr(evaluator, "index_history", lambda: hist_from(range(100, 165)))
    monkeypatch.setattr(stats, "today", lambda: days[-1])
    monkeypatch.setattr(stats, "index_prices", lambda: {})
    for version in ("reversal", "trend", "bottom", "momentum", "v1"):
        insert_analysis(version=version)
    assert evaluator.evaluate_pending() == 5
    assert evaluator.evaluate_pending() == 0
    early = stats.period_stats(stats.sample_set(asof=days[2]))
    assert not any(row["seen"] for row in early if row["main"])
    rows = stats.period_stats(stats.sample_set())
    for r in rows:
        assert r["seen"] == r["paired"] == r["buys"] == 1
        assert r["excess"] == r["mean"] - r["n"]
        if r["n"] >= 3:
            assert r["worst"] == -25.0 and r["peak"] == 20.0
    assert {r["version"]: r["n"] for r in rows if r["main"]} == {
        "reversal": 3, "trend": 20, "bottom": 20, "momentum": 5, "v1": 5}
    assert styles.period("v1", "mid") == 20
    assert {r["version"] for r in rows if r["n"] == 60} == {"trend", "bottom"}
    assert next(r for r in rows if r["main"] and r["version"] == "reversal")["mean"] == 10
    html = TestClient(app).get("/review").text
    assert "短线动量" in html and "抄底观察" in html and ">T+60<" in html and ">momentum<" not in html


def test_strict_mode_uses_active_signature(tmp_db, monkeypatch):
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"model": "test"})
    ai_quality.set_mode("strict_tool")
    assert stats.model_identity()[1]["bottom"] == analyzer.prompt_hash("bottom", strict_submission=True)
    ai_quality.set_mode("off")
    assert stats.model_identity()[1]["bottom"] != analyzer.prompt_hash("bottom", strict_submission=True)
