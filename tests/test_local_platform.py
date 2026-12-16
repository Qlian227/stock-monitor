"""单机研究站验收。覆盖导航、模拟盘退役、复盘质量和本地请求。"""

import pytest
from fastapi.testclient import TestClient

from stock_monitor import cache, db, report
from stock_monitor.main import app
from stock_monitor.review import stats
from .review_samples import local_review, snapshot

client = TestClient(app)


def test_schema_routes_and_decisions_no_trading(tmp_db):
    db.init_db()
    with db.get_db() as conn:
        names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"sim_trades", "equity_curve", "sim_account"}.isdisjoint(names)
        assert "trade_id" not in {r["name"] for r in conn.execute("PRAGMA table_info(analyses)")}
        assert {"decision_outcomes", "watchlist", "analyses"} <= names
    assert client.get("/paper").status_code == client.post("/paper/settle").status_code == 404
    for path in ("/review", "/settings", "/analyses"):
        response = client.get(path)
        assert response.status_code == 200
        assert "模拟盘" not in response.text and 'href="/paper' not in response.text


def test_tracked_and_excess_counts_are_paired(tmp_db, monkeypatch):
    local_review(monkeypatch)
    monkeypatch.setattr(report, "_index_daily_pct", lambda: {})
    with db.get_db() as conn:
        for i, (version, t5, excess) in enumerate(
            [("v1", 2, 3), ("v1", -4, None), ("v1", None, None), ("v2", 3, 1), ("mock", 10, 8)], 1
        ):
            conn.execute(
                """INSERT INTO analyses (id,symbol,decision,strategy_version,created_at,price_at_decision,confidence,snapshot)
                            VALUES (?, ?,'buy',?,'2026-11-05 16:00:00',10,0.6,?)""",
                (i, f"6{i:05}",version,snapshot("2026-11-05",version)),
            )
            conn.execute(
                """INSERT INTO decision_outcomes (analysis_id,symbol,decision,base_close,t5_pct,idx_t5_pct,excess_t5_pct)
                            VALUES (?, ?,'buy',10,?,?,?)""",
                (i, f"6{i:05}", t5, t5-excess if excess is not None else None,excess),
            )
    v = stats.strategy_stats()[0]
    assert v["n_analyses"] == 3 and v["n_tracked"] == 2 and v["buy_hit_t5"] == 1
    assert v["buy_with_excess"] == 1
    data = report.collect()
    assert data["metrics"]["avg_excess_t5"] == 2
    assert data["n_buys"] == 3 and data["n_excess"] == 2
    html = report.render_html(data)
    assert "模拟盘" not in html and "总盈亏" not in html and "样本" in html


def test_monitored_quotes_flow_through_cache_and_delete(tmp_db, monkeypatch):
    from stock_monitor import monitor
    from stock_monitor.datasource import em

    cache.invalidate()
    with db.get_db() as conn:
        conn.execute("INSERT INTO watchlist(symbol, name, added_at) VALUES ('600519','示例', '2026-10-05')")
    assert client.put("/monitor/rules/600519", json={"values": {"drawdown": 3}}).status_code == 200
    called = []
    payload = {
        "f1": 2,
        "f2": 1000,
        "f3": 50,
        "f12": "600519",
        "f14": "示例",
        "f15": 1100,
        "f124": 1796955600,
        "f5": 100,
    }

    def quote(path, params, **kw):
        assert {"f15", "f124"} <= set(params["fields"].split(","))
        return {"data": {"diff": [payload]}}

    from stock_monitor.datasource import kline

    monkeypatch.setattr(kline, "batch_spot", lambda syms: {})
    monkeypatch.setattr(em, "_get", quote)
    monkeypatch.setattr(monitor, "evaluate", lambda quotes, source: called.append(quotes))
    result = client.get("/quotes").json()
    assert result["quotes"]["600519"]["high"] == 11 and result["quotes"]["600519"]["quote_time"] == 1796955600
    assert client.get("/quotes").json()["quotes"] == result["quotes"] and len(called) == 1
    assert monitor.has_rules()
    assert client.post("/watchlist/600519/delete", follow_redirects=False).status_code == 303
    assert not monitor.has_rules()
    cache.invalidate()


def test_tencent_uses_exchange_time_and_high(monkeypatch):
    from datetime import datetime
    from stock_monitor.datasource import kline

    fields = [""] * 40
    fields[2], fields[3], fields[6], fields[30], fields[33] = "600519", "20", "200", "20261211101702", "22"
    result = kline._parse_spot("600519", "~".join(fields))
    assert result["high"] == 22
    assert result["quote_time"] == int(datetime.fromisoformat("2026-12-11T10:17:02+08:00").timestamp())


def test_partial_quote_does_not_start_30s_failure_cooldown(monkeypatch):
    from stock_monitor.web import live
    from concurrent.futures import ThreadPoolExecutor

    cache.invalidate()
    key = "quotes:562590"
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(live.read, key, lambda: {"pending": True})
        assert task.result()[1] == "loading"
    from time import monotonic, sleep

    until = monotonic() + 1
    while key in live._active and monotonic() < until:
        sleep(0.001)
    assert not cache.peek("retry:" + key)
    cache.invalidate()


def test_settings_list_sources_and_submit_history_only(tmp_db, monkeypatch):
    from stock_monitor import jobs
    from stock_monitor.datasource import history

    tasks = []
    monkeypatch.setattr(jobs, "submit", lambda name, fn, **kw: tasks.append((name, fn)) or "job")
    monkeypatch.setattr(history, "window", lambda *a, **k: pytest.fail("不应在页面请求期间同步日线"))
    html = client.get("/settings").text
    assert "沪深行情" in html and "Money Tree" in html and "巨潮" in html
    r = client.post("/settings/history", follow_redirects=False)
    assert r.status_code == 303 and "msg=" in r.headers["location"] and len(tasks) == 1
    assert not jobs.find_running("收盘日循环")


def test_settings_model_update_is_atomic_and_host_scoped(tmp_db, monkeypatch):
    from stock_monitor import analyzer

    db.set_setting("llm_api_key", "old-secret-for-origin")
    db.set_setting("llm_base_url", "https://local-model.test/api")
    db.set_setting("llm_model", "old")
    rejected = client.post(
        "/settings/save",
        data={"base_url": "https://local-model.test/api", "model": "new", "llm_timeout": "-1"},
        follow_redirects=False,
    )
    assert "err=" in rejected.headers["location"]
    assert analyzer.llm_config()["model"] == "old"
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: pytest.fail("不应向其他地址转发密钥"))
    for op in ("save", "test"):
        r = client.post(
            "/settings/" + op,
            data={"base_url": "https://different.test", "model": "new"},
            follow_redirects=False,
        )
        assert "err=" in r.headers["location"]
    assert "old-secret-for-origin" not in client.get("/settings").text
    assert (
        client.post(
            "/settings/save",
            headers={"origin": "https://external.test"},
            data={"base_url": "https://external.test", "model": "m", "api_key": "new"},
        ).status_code
        == 403
    )


def test_scan_selection_rejects_bad_batch_or_missing_model(tmp_db, monkeypatch):
    from stock_monitor.web import routes

    monkeypatch.setattr(routes.jobs, "submit", lambda *a, **kw: pytest.fail("费用参数错误，不应排队"))
    monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": ""})
    for n in (0, -1, 11, 100000):
        assert client.post("/scan/analyze", data={"n": str(n)}).status_code == 422
    res = client.post("/scan/analyze", data={"n": "5"}, follow_redirects=False)
    assert res.status_code == 303 and "err=" in res.headers["location"]


@pytest.mark.parametrize("origin", ["settings", "manual", "timer"])
def test_daily_sync_rebuilds_public_results_once_even_if_precompute_fails(tmp_db, monkeypatch, origin):
    from types import SimpleNamespace
    from stock_monitor import bottom, jobs, scheduler
    from stock_monitor.datasource import history, listings
    from stock_monitor.review import signals

    seen = []

    def precompute():
        seen.append("precomputed")
        assert cache.peek("research:month") is None
        raise OSError("只读缓存目录")

    monkeypatch.setattr(signals, "precompute", precompute, raising=False)
    monkeypatch.setattr(scheduler.trading_days, "is_trade_date", lambda *a: True)
    monkeypatch.setattr(listings, "market_snapshot", lambda: {"date": "2026-12-11"})
    monkeypatch.setattr(history, "window", lambda *a, **k: SimpleNamespace(dates=("2026-12-11",)))
    monkeypatch.setattr(
        bottom,
        "full_scan",
        lambda **kw: dict(universe=2, kline_ok=2, kline_failed=0, entered=1, transitions=0, exited=0),
    )
    tasks = []
    monkeypatch.setattr(jobs, "submit", lambda name, fn, **kw: tasks.append(fn) or "job")
    cache.store("research:month", 60, "previous")
    if origin == "timer":
        scheduler.bottom_full_scan_job()
    else:
        route = "/settings/history" if origin == "settings" else "/bottom/scan/full"
        assert client.post(route, follow_redirects=False).status_code == 303
    assert len(tasks) == 1 and not seen
    assert tasks[0]()
    assert seen == ["precomputed"] and cache.peek("research:month") is None
    cache.invalidate()


def test_new_install_creates_private_storage_and_reuses_it(tmp_path, monkeypatch):
    from stock_monitor.config import get_settings

    database=tmp_path/"personal"/"data"/"stock.db"
    monkeypatch.setenv("DB_PATH",str(database))
    get_settings.cache_clear()
    try:
        db.init_db()
        assert database.stat().st_mode & 0o077 == 0
        assert database.parent.stat().st_mode & 0o077 == 0
        with db.get_db() as conn:
            conn.execute("insert into settings(key,value,updated_at) values('fixture','preserve','2026-12-11')")
            for suffix in ("-shm","-wal"):
                assert database.with_name(database.name+suffix).stat().st_mode & 0o077 == 0
        db.init_db()
        assert db.get_setting("fixture") == "preserve"
    finally:
        get_settings.cache_clear()
