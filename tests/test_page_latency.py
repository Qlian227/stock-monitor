"""冷启动回归：故障源不能阻塞 HTML，行情到达时有可更新的 DOM。"""

import threading

import pytest
from fastapi.testclient import TestClient

from stock_monitor import bottom, cache, report, scanner, trading_days
from stock_monitor.datasource import kline
from stock_monitor.db import get_db
from stock_monitor.main import app
from stock_monitor.web import home, routes


@pytest.fixture
def pages(tmp_db, monkeypatch):
    cache.invalidate()
    monkeypatch.setattr(routes.em, "batch_spot", lambda *args, **kwargs: {})
    monkeypatch.setattr(kline, "batch_spot", lambda syms: {})
    monkeypatch.setattr(routes, "_warm_async", lambda *a: None)
    cache.store("market_overview", 300, {"china": [], "overseas": [], "usdcny": None})
    cache.store("bottom:watch", 300, {})
    cache.store("boards", 120, {})
    cache.store("page:halted", 600, set())
    cache.store("listings:market", 600, {})
    cache.store("listings:boards", 600, {})
    with get_db() as db:
        db.execute("INSERT INTO watchlist (symbol,name,added_at) VALUES ('600519','测试','2026-01-01')")
    yield TestClient(app)
    cache.invalidate()


def test_first_price_has_a_target(pages, monkeypatch):
    monkeypatch.setattr(trading_days, "is_trade_date", lambda d: True)
    html = pages.get("/monitor").text
    assert 'id="price-600519"' in html and 'id="pct-600519"' in html


@pytest.mark.parametrize("path", ["/", "/bottom", "/bottom/group?status=all", "/iterate"])
def test_page_does_not_wait_for_feed(path, pages, monkeypatch):
    released = threading.Event()
    started = threading.Event()
    done = threading.Event()

    def slow(*args, **kwargs):
        started.set()
        released.wait(2)
        done.set()
        return {}

    monkeypatch.setattr(home, "today", lambda: "2026-09-15")  # 工作日首页才请求交易日历。
    monkeypatch.setattr(trading_days, "is_trade_date", slow)
    monkeypatch.setattr(bottom, "board_map", slow)
    monkeypatch.setattr(
        bottom,
        "watch_rows",
        lambda: [
            dict(
                symbol="600519",
                name="测试",
                industry="行业",
                status="falling",
                price=10,
                drop_20d=-20,
                pct_change=1,
                bias_ma20=-2,
                drawdown_80d=-15,
                consec_down=3,
                up_days_10=2,
                first_seen="2026-01-01",
                vol_note="",
            )
        ],
    )
    monkeypatch.setattr(report, "_index_daily_pct", slow)
    if path == "/iterate":
        from .review_samples import local_review, snapshot

        day = local_review(monkeypatch)[0]
        with get_db() as db:
            cur = db.execute("""INSERT INTO analyses
                (symbol, name, decision, confidence, reasons, risks, summary, strategy_version, snapshot, created_at, price_at_decision)
                VALUES ('600519','测试','hold',0.5,'[]','[]','','v1',?,?,10)""", (snapshot(day), day))
            db.execute(
                """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close, t5_pct)
                          VALUES (?, '600519', 'hold', 10, 1)""",
                (cur.lastrowid,),
            )
    try:
        response = pages.get(path)
        assert response.status_code == 200
        assert started.wait(1)
        assert not done.is_set(), f"{path} 等待了外部行情"
    finally:
        released.set()
        done.wait(1)


def test_scan_does_not_report_fake_zero_when_cold(pages, monkeypatch):
    started, release, done = threading.Event(), threading.Event(), threading.Event()

    def waiting():
        started.set()
        release.wait(2)
        cache.store("listings:market", 120, {})
        done.set()

    cache.invalidate("listings:market")
    monkeypatch.setattr(scanner.listings, "market_snapshot", waiting)
    try:
        html = pages.get("/scan").text
        assert started.wait(1) and not done.is_set()
        assert "有效报价 0 只" not in html and "data-pending" in html
        assert 'action="/scan/analyze' not in html
    finally:
        release.set()
        done.wait(1)


def test_scan_reuses_memory_and_tracks_replaced_quotes_and_late_boards(pages, monkeypatch):
    calls = []
    original = scanner.market_scan

    def record(snapshot):
        calls.append(1)
        return original(snapshot)

    monkeypatch.setattr(scanner, "market_scan", record)
    monkeypatch.setattr(scanner.listings, "market_snapshot", lambda: pytest.fail("有快照时不重新获取"))
    row = {"f2": 10, "f3": 4, "f12": "600519", "f14": "样例", "f8": 4, "f10": 3, "f62": 1e6, "f100": "白酒"}
    snapshot = {"rows": [row], "date": "2026-12-11", "requested": 1, "fetched": "15:00"}
    cache.store("listings:market", 90, snapshot)
    first = pages.get("/scan").text
    assert "有效报价 1 只" in first and "data-pending" not in first and "+4.00%" in first
    cache.store("boards", 90, {"白酒": {"level": "2", "code": "BK0194"}})
    assert 'href="/research?board=BK0194"' in pages.get("/scan?sort=price").text
    assert len(calls) == 1
    cache.store("listings:market", 90, {**snapshot, "rows": [dict(row, f3=5)]})
    second = pages.get("/scan").text
    assert "+5.00%" in second and "+4.00%" not in second and len(calls) == 2


def test_refresh_updates_next_poll_and_watchlist_change(pages, monkeypatch):
    calls = []

    def batch(symbols, **kwargs):
        calls.append(symbols)
        return {s: {"price": len(calls), "pct_change": 1} for s in symbols}

    monkeypatch.setattr(routes.em, "batch_spot", batch)
    assert pages.post("/quotes/refresh").json()["quotes"]["600519"]["price"] == 1
    assert pages.get("/quotes").json()["quotes"]["600519"]["price"] == 1
    with get_db() as db:
        db.execute("INSERT INTO watchlist (symbol,name,added_at) VALUES ('600000','新增','2026-01-02')")
    assert "600000" in pages.get("/quotes").json()["quotes"]


def test_scan_failure_cannot_launch_selection(pages, monkeypatch):
    import time

    def unavailable(**kwargs):
        raise ValueError("未获得完整快照")

    cache.invalidate("listings:market")
    monkeypatch.setattr(scanner.listings, "market_snapshot", unavailable)
    pages.get("/scan")
    for _ in range(100):
        if cache.peek("retry:listings:market"):
            break
        time.sleep(0.01)
    html = pages.get("/scan").text
    assert "无法生成本次候选名单" in html
    assert 'action="/scan/analyze' not in html


def test_quote_fallback_on_batch_error(pages, monkeypatch):
    def unavailable(symbols, **kwargs):
        raise RuntimeError("502")

    monkeypatch.setattr(routes.em, "batch_spot", unavailable)
    monkeypatch.setattr(kline, "batch_spot", lambda syms: {"600519": {"price": 12.345, "pct_change": None}})
    result = pages.get("/quotes").json()
    assert result["quotes"]["600519"]["price"] == 12.345
    assert result["missing"] == []
    assert pages.get("/quotes").json()["time"] == result["time"]


def test_historical_indicators_labelled_without_affecting_ranking(pages, monkeypatch):
    from stock_monitor.db import dumps

    monkeypatch.setattr(trading_days, "is_trade_date", lambda d: True)
    with get_db() as db:
        for source, version, day in [
            ("live", "v1", "2026-01-03"),
            ("backfill", "v1", "2026-01-02"),
            ("live", "mock", "2026-01-04"),
        ]:
            snapshot = {"stock": {"indicators": {"date": day, "volume_ratio": 9, "rsi14": 45}}}
            db.execute(
                """INSERT INTO analyses
                (symbol, name, decision, confidence, reasons, risks, summary, strategy_version, snapshot, created_at, source)
                VALUES ('600519','测试','hold',0.5,'[]','[]','',?,?,'2026-01-01',?)""",
                (version, dumps(snapshot), source),
            )
    html = pages.get("/monitor").text
    assert "历史 · 2026-01-03" in html
    assert "历史 · 2026-01-04" not in html and "历史 · 2026-01-02" not in html
    assert 'class="row-other"' in html


def test_calendar_backoff_when_first_load_fails(monkeypatch):
    calls = []

    def down(day):
        calls.append(day)
        raise ValueError("501")

    monkeypatch.setattr(trading_days, "_cache", None)
    monkeypatch.setattr(trading_days, "_last_fail", 0)
    monkeypatch.setattr(trading_days, "_refresh_days", down)
    assert trading_days.trade_dates() == trading_days.trade_dates()
    assert len(calls) == 1


def test_refresh_heartbeat_preserves_all_rows_without_per_stock_requests(pages, monkeypatch):
    from stock_monitor.datasource import history, stock

    with get_db() as db:
        db.executemany(
            """INSERT INTO bottom_watchlist
            (symbol, name, status, first_seen, last_seen, stats, updated_at)
            VALUES (?, '测试', 'falling', '2026-01-01', '2026-01-01', '{}', '2026-01-01')""",
            [(str(600000 + i),) for i in range(25)],
        )

    def missing(*args, **kwargs):
        assert not kwargs.get("sync")
        raise history.HistoryUnavailable("缺少日线")

    monkeypatch.setattr(history, "expected_day", lambda snapshot: "2026-12-11")
    monkeypatch.setattr(history, "window", missing)
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **kw: pytest.fail("意外逐股查询"))
    counts = bottom.refresh_members()
    assert counts["refreshed"] == 0 and counts["failed"] == 25
    assert counts["transitions"] == 0 and len(bottom.watch_rows()) == 25


def test_quote_page_shows_index_before_slow_trends(pages, monkeypatch):
    monkeypatch.setattr(trading_days, "is_trade_date", lambda d: False)
    monkeypatch.setattr(routes.market, "market_overview", lambda: None)
    cache.invalidate("market_overview")
    cache.store("idx_spot:all", 300, [{"name": "上证指数", "price": 123, "pct_change": 0}])
    html = pages.get("/").text
    block = html.split('id="market-overview"', 1)[1].split('class="home-grid"', 1)[0]
    assert "上证指数" in block and "data-pending" in block and "近 5 日" in block


def test_market_scan_reads_single_snapshot(pages, monkeypatch):
    calls = []

    def snapshot():
        calls.append(1)
        return {
            "rows": [{"f2": 10, "f3": 4, "f12": "600519", "f14": "样例", "f8": 4, "f10": 3, "f62": 1e6}],
            "date": "2026-12-11",
            "requested": 1,
            "fetched": "15:00",
        }

    monkeypatch.setattr(scanner.listings, "market_snapshot", snapshot)
    result = scanner.market_scan()
    assert result["pool_size"] == 1 and result["styles"][0]["candidates"][0]["symbol"] == "600519"
    assert len(calls) == 1


def test_technical_warm_does_not_load_llm_evidence(pages, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("请求了 LLM 专用资料")

    monkeypatch.setattr(routes.market, "stock_context", forbidden)
    monkeypatch.setattr(routes.market, "stock_news", forbidden)
    monkeypatch.setattr(routes.em, "fund_flow", forbidden)
    cache.store("ind:600519", 300, {"rsi14": 38})
    cache.store("profile:600519", 300, {"industry": "行业"})
    assert routes.warm_dashboard_cache(["600519"])["ok"] == 1
    assert cache.peek("ctx:600519")["industry"] == "行业"


def test_home_quotes_display_while_market_is_loading(pages, monkeypatch):
    """可用的自选不会被更慢的市场深度阻塞，半批自选带进度标记。"""
    from datetime import datetime
    from stock_monitor import quotes

    now = datetime.fromisoformat("2026-12-11T10:00:00+08:00")
    monkeypatch.setattr(quotes, "_now", lambda: now)
    monkeypatch.setattr(home.monitor, "in_window", lambda *a, **kw: True)
    snap = {"quotes": {"600519": {"price": 12.34, "pct_change": 1, "quote_time": int(now.timestamp())}}}

    def local_only(key, fetch):
        if key == "listings:market":
            return None, "loading"
        if key.startswith("quotes:"):
            return snap, "loading" if snap.get("pending") else "ready"
        return cache.peek(key), "ready"

    monkeypatch.setattr(home.live, "read", local_only)
    for partial in (True, False):
        snap["pending"] = partial
        block = pages.get("/home/sections").text.split('id="home-watch"', 1)[1].split("</section>", 1)[0]
        assert "12.34" in block and 'data-available="1"' in block
        assert ("data-pending" in block) is partial
