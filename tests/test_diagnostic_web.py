"""离线重放历史资金待核与新诊断，始终只用测试账户。"""

from fastapi.testclient import TestClient
from stock_monitor import ai_quality, db
from stock_monitor.main import app


def pending():
    rows = [
        {"date": f"2026-12-{day:02}", "main_net": amount, "source": "东财历史资金流"}
        for day, amount in zip(
            [9, 10, 11, 14, 15], [-1107527888, -372006864, -787126496, -1122873120, -172770288]
        )
    ]
    stock = {
        "fund_flow": rows,
        "flow_summary": {
            "days": 5,
            "continuous": True,
            "start": rows[0]["date"],
            "end": rows[-1]["date"],
            "streak": -5,
        },
    }
    audit = {
        "quality": "partial",
        "flow_issues": ["summary", "counterevidence"],
        "anchors": {},
        "outlook": {},
        "asof": "2026-12-15",
    }
    with db.get_db() as conn:
        conn.execute(
            "INSERT INTO analyses(id,symbol,decision,strategy_version,created_at,snapshot,reasons,risks) VALUES(359,'600410','pending','v1',?,?,'[]','[]')",
            (db.now(), db.dumps({"audit": audit, "stock": stock})),
        )
    return ai_quality.record("600410", model="m", strategy_version="v1", status="partial", analysis_id=359)


def test_historical_pending(tmp_db):
    key = pending()
    c = TestClient(app)
    for path in ("/analysis/359", "/ai/quality/" + key):
        page = c.get(path).text
        assert "原句" in page and "综合结论" in page and "反向证据" in page
        assert "-35.62" in page and "-172,770,288" in page and "2026-12-09" in page
        assert "东财历史资金流" in page and "逐日记录不足或方向不符" not in page


def test_diagnostic_allowlist(tmp_db):
    key = ai_quality.record(
        "000678",
        model="local",
        strategy_version="v1",
        status="failed",
        diagnostics={
            "stage": "validate",
            "change_status": "vague",
            "confidence_type": "string",
            "confidence_status": "percent_string",
            "confidence_value": "unsafe",
            "raw": "unsafe",
            "missing_fields": ["unsafe", "confidence"],
            "tool_calls": 2,
        },
    )
    d = ai_quality.detail(key)["diagnostics"]
    assert d["tool_calls"] == 2 and "unsafe" not in str(d)
    assert "置信度" in TestClient(app).get("/ai/quality/" + key).text


def test_migrate_old_and_isolate(tmp_db, monkeypatch):
    from stock_monitor.config import get_settings

    key = pending()
    with db.get_db() as conn:
        conn.execute("ALTER TABLE ai_quality DROP COLUMN diagnostics")
        conn.execute("ALTER TABLE job_runs DROP COLUMN partial")
        conn.execute("INSERT INTO job_runs(name,status,done) VALUES('历史记录','done',7)")
    db.init_db()
    db.init_db()
    assert ai_quality.detail(key)["diagnostics"] == {}
    c = TestClient(app)
    prior = c.get("/jobs/status").json()["last_run"]
    assert prior["partial"] == 0 and prior["done"] == 7
    page = c.get("/stock/600410").text
    assert "实时源未提供" in page and "/analysis/359#fund-evidence" in page and key in page
    with monkeypatch.context() as other:
        other.setenv("DB_PATH", str(tmp_db.with_name("other.db")))
        get_settings.cache_clear()
        db.init_db()
        assert c.get("/ai/quality/" + key).status_code == 404
        assert "/analysis/359#" not in c.get("/stock/600410").text
        assert c.get("/analysis/359", follow_redirects=False).status_code == 303
    get_settings.cache_clear()


def test_explain_details_filter_stats(tmp_db):
    from stock_monitor import flow_checks

    issue = {
        "field": "summary",
        "claim": "主力累计净流出",
        "code": "amount",
        "days": 5,
        "end_date": "2026-12-15",
        "conflict_date": "2026-12-10",
        "reason": "secret-value",
        "actual_amount": -3562304656,
        "reported_amount": -3500000000,
    }
    raw = {
        "stage": "flow",
        "flow_details": [
            issue,
            dict(
                issue,
                days=True,
                conflict_date="2026-12-32",
                actual_amount=float("inf"),
                reported_amount="secret-value",
            ),
        ],
    }
    key = ai_quality.record(
        "600410", model="offline", strategy_version="v1", status="partial", diagnostics=raw
    )
    with db.get_db() as conn:
        data = conn.execute("SELECT diagnostics FROM ai_quality WHERE key=?", (key,)).fetchone()[0]
        assert "secret-value" not in data
    d = ai_quality.detail(key)["diagnostics"]["flow_details"]
    assert d[0]["reason"] == flow_checks.REASONS["amount"]
    assert not {"days", "actual_amount", "conflict_date", "reported_amount"} & d[1].keys()
    c = TestClient(app)
    html = c.get("/ai/quality/" + key).text
    assert "5 个交易日" in html and "-3,562,304,656" in html and "首个冲突日 2026-12-10" in html
    assert ai_quality.stats(model="offline")["top_reasons"] == [(flow_checks.REASONS["amount"], 1)]
    assert not ai_quality.stats(model="other")["top_reasons"]


def test_pending_not_success_batch_scan_daily(tmp_db, monkeypatch):
    from stock_monitor import analyzer, scanner, scheduler
    from stock_monitor.web import routes

    symbols = ["600410", "000678"]

    def analyze(symbol, **kw):
        return {
            "id": 5,
            "name": symbol,
            "decision": "pending" if symbol == "600410" else "hold",
            "confidence": None if symbol == "600410" else 0.5,
        }

    monkeypatch.setattr(analyzer, "analyze", analyze)
    monkeypatch.setattr(
        scanner,
        "market_scan",
        lambda: {
            "styles": [
                {"style": "trend", "label": "测试", "candidates": [{"symbol": s, "name": s} for s in symbols]}
            ]
        },
    )
    result = scanner.analyze_top(2)
    assert result["partial"] == result["analyzed"] == 1 and result["errors"] == 0
    assert [r["symbol"] for r in result["decisions"]] == ["000678"]
    batch = routes._run_batch(symbols, {})
    assert "成功 1 · 失败 0 · 资金待核 1" in batch
    with db.get_db() as conn:
        conn.execute("INSERT INTO watchlist(symbol,name,added_at) VALUES('600410','测试',?)", (db.now(),))
    calls = []

    def once(symbol):
        calls.append(symbol)
        pending()
        return analyze(symbol)

    monkeypatch.setattr(analyzer, "analyze", once)
    monkeypatch.setattr(scheduler, "_evaluate", dict)
    monkeypatch.setattr(scheduler, "_current_default_version", lambda: "v1")
    daily = scheduler.run_daily_cycle()
    assert daily["analyzed"] == daily["errors"] == 0 and daily["partial"] == 1
    assert db.loads(db.get_setting("daily_cycle_at"))["partial"] == 1
    assert scheduler.run_daily_cycle()["skipped_today"] == 1 and calls == ["600410"]


def test_job_pending_link(tmp_db, monkeypatch):
    from stock_monitor import analyzer, jobs

    from tests.test_ai_web import _finish

    monkeypatch.setattr(
        analyzer, "analyze", lambda symbol: {"id": 359, "name": "测试", "decision": "pending"}
    )
    c = TestClient(app)
    dest = c.post("/analyze/600410?view=stock", follow_redirects=False).headers["location"]
    job_id = dest.split("=")[-1]
    _finish(job_id)
    row = next(x for x in jobs.summary()["recent_done"] if x["id"] == job_id)
    assert row["status"] == "done" and row["quality"] == "partial" and row["analysis_id"] == 359


def test_batch_partial_persists(tmp_db, monkeypatch):
    import time

    from stock_monitor import analyzer, jobs
    from stock_monitor.web import routes

    monkeypatch.setattr(analyzer, "analyze", lambda symbol: {"decision": "pending"})
    job_id = jobs.submit("批量分析", lambda: routes._run_batch(["600410"], {}))
    for _ in range(150):
        if jobs.last_run():
            break
        time.sleep(0.01)
    state = TestClient(app).get("/jobs/status").json()
    row = next(x for x in state["recent_done"] if x["id"] == job_id)
    assert row["quality"] == "partial" and row["progress"]["partial"] == 1
    assert state["last_run"]["partial"] == 1 and state["last_run"]["done"] == 0
