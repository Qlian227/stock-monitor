"""条件选股仅使用隔离后的日线与行情快照。"""
import threading
from time import monotonic, sleep
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from stock_monitor import cache, research
from stock_monitor.datasource import history, listings
from stock_monitor.main import app

client = TestClient(app)
DATES = tuple(f"2026-11-{day:02}" for day in range(1, 22))


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_db):
    cache.invalidate()

    def offline(*args, **kwargs):
        pytest.fail("意外外网请求")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", offline)
    yield
    cache.invalidate()


@pytest.fixture
def market(monkeypatch):
    prices = np.array([
        [10] * 7 + [15, 13] + [12] * 7 + [11, 11.2, 11.5, 11.6, 11.8],
        [10] * 13 + [12, 10.8, 11, 11.1, 11.2, 11.5, 11.7, 12.5],
        [10] * 20 + [11], [10] * 19 + [15, 12],
        *([[10] * 21] * 26)], dtype=float)
    volumes = np.full_like(prices, 100)
    volumes[0, -3:] = 70
    volumes[[1, 2], -1] = 150
    symbols = tuple(str(600000 + i) for i in range(len(prices)))
    window = SimpleNamespace(dates=DATES, close=prices, symbols=symbols, volume=volumes,
                             complete=np.ones(len(prices), dtype=bool))
    quotes = [{"f12": s, "f2": float(last), "f14": f"股票{i}", "f100": "测试行业" if i == 0 else "银行"}
              for i, (s, last) in enumerate(zip(symbols, prices[:, -1]))]
    snapshot = {"rows": quotes, "date": DATES[-1]}
    monkeypatch.setattr(listings, "market_snapshot", lambda: snapshot)
    monkeypatch.setattr(history, "window", lambda *a, **kw: window, raising=False)
    return snapshot, window


def test_complete_adjusted_prices_only(market):
    snapshot, window = market
    quotes = snapshot["rows"]
    quotes[-4]["f14"] = "*ST示例"
    quotes[-3]["f14"] = "退市样例"
    quotes[-2]["f2"] = 6.1
    window.complete[-1] = False
    data = research.screen(research.monthly_series(None))
    assert data["coverage"] == 26
    window.complete[:6] = False
    with pytest.raises(ValueError, match="重叠不足"):
        research.monthly_series(None)


def test_filters_threshold_endpoints_recovery_and_trading_volume(market):
    month = research.monthly_series(None)
    data = research.screen(month)
    assert data["counts"] == {"swing": 3, "shrink": 1, "stable": 1, "breakout": 2}
    assert [r["symbol"] for r in data["rows"]] == ["600000", "600003", "600001"]
    assert research.screen(month, still=True)["total"] == 2
    assert research.screen(month, rise=21)["total"] == 2
    first = research.screen(month, mode="shrink")["rows"][0]
    assert first["volume_ratio"] == pytest.approx(.7)
    assert first["days_since_low"] == 4
    assert (first["low"], first["peak"], first["trough"]) == (6, 7, 16)
    assert first["flags"] == ["冲高回撤", "缩量回调", "初步企稳"]
    breakout = research.screen(month, mode="breakout", rise=100)
    assert breakout["total"] == 2
    no_dip = next(r for r in breakout["rows"] if r["symbol"] == "600002")
    assert no_dip["drop"] is None and no_dip["peak"] is None
    assert no_dip["breakout_ratio"] == pytest.approx(1.5)
    assert no_dip["prior_high"] == 10


def test_search_sort_page_and_home_signals(market):
    month = research.monthly_series(None)
    assert research.screen(month, q="测试行业")["total"] == 1
    assert research.screen(month, q="股票3")["rows"][0]["symbol"] == "600003"
    assert research.screen(month, allowed=set())["total"] == 0
    assert research.screen(month, allowed={"600001"})["counts"]["swing"] == 1
    assert research.screen(month, sort="from_peak", page_size=1)["rows"][0]["symbol"] == "600000"
    assert research.screen(month, sort="rebound", page_size=1)["rows"][0]["symbol"] == "600001"
    assert research.screen(month, page=2, page_size=2)["rows"][0]["symbol"] == "600001"
    assert research.signals() is None
    cache.store("research:month", 600, month)
    assert research.signals(limit=2)["day"] == DATES[-1]
    assert len(research.signals(limit=2)["rows"]) == 2
    assert research.signals(symbol="600002")["rows"][0]["flags"] == ["放量突破"]
    assert research.signals(symbol="600022")["rows"] == []
    assert research.signals(symbol="600022")["covered"]
    assert not research.signals(symbol="999999")["covered"]
    assert research.signals(limit=0)["counts"] == research.screen(month)["counts"]


def test_screens_nonblocking_and_share_one_window(market, monkeypatch):
    started, finish = threading.Event(), threading.Event()
    calls = []
    get_month = research.monthly_series

    def load(progress):
        calls.append(1)
        progress(8, 21)
        started.set()
        assert finish.wait(3)
        return get_month(progress)

    url = "/opportunities/screen"
    monkeypatch.setattr(research, "monthly_series", load)
    assert "冲高回撤" in client.get("/opportunities").text
    assert "热点" in client.get("/research").text
    for qp in ("drop=0", "rise=101", "mode=bad", "sort=bad", "page=-1", "q=" + "x" * 90):
        assert client.get(url + "?" + qp).status_code == 422
    assert client.get(url + "?board=bad").status_code == 400
    assert not calls
    try:
        assert client.get(url).status_code == 202
        assert started.wait(2)
        assert client.get(url + "?mode=stable").json() == {"done": 8, "total": 21}
    finally:
        finish.set()
    deadline = monotonic() + 2
    while cache.peek("research:month") is None and monotonic() < deadline:
        sleep(.01)
    assert client.get(url).json()["total"] == 3
    assert client.get(url + "?rise=30").json()["total"] == 2
    assert client.get(url + "?mode=breakout").json()["total"] == 2
    assert calls == [1]


def test_board_limit_never_silently_widens_scope(market, monkeypatch):
    url = "/opportunities/screen?board=BK0001"
    cache.store("research:month", 600, research.monthly_series(None))
    monkeypatch.setattr(research, "directions", lambda code: [
        {"code": "BK0001", "name": "测试板块", "day": DATES[-1]}] if code == "BK0001" else [])
    monkeypatch.setattr(research, "leaders", lambda _: {"day": DATES[-1], "rows": [{"symbol": "600001"}]})
    data = client.get(url).json()
    assert data["board"]["name"] == "测试板块" and data["total"] == 1
    monkeypatch.setattr(research, "leaders", lambda _: {"day": DATES[0], "rows": []})
    assert client.get(url).status_code == 503
    assert client.get("/opportunities/screen?board=BK9999").status_code == 404


def test_upstream_error_is_not_rendered_as_zero_matches():
    cache.store("retry:research:month", 30, True)
    response = client.get("/opportunities/screen")
    assert response.status_code == 503 and "error" in response.json()


def test_offline_prewarm_does_not_call_network_and_can_be_retried(market, monkeypatch):
    from stock_monitor.web.opportunity_routes import ensure_month

    snapshot, window = market
    calls = []

    def load(day, **kw):
        calls.append(kw["sync"])
        if not kw["sync"]:
            raise ValueError("本地数据不足")
        return window

    monkeypatch.setattr(history, "window", load)
    monkeypatch.setattr(listings, "market_snapshot", lambda: pytest.fail("首页不得自行拉取市场行情"))
    assert ensure_month()[0] is None and not calls
    cache.store("listings:market", 120, snapshot)
    ensure_month()
    deadline = monotonic() + 2
    while not calls and monotonic() < deadline:
        sleep(.01)
    assert calls == [False]
    monkeypatch.setattr(listings, "market_snapshot", lambda: snapshot)
    assert client.get("/opportunities/screen").status_code == 202
    while cache.peek("research:month") is None and monotonic() < deadline:
        sleep(.01)
    assert calls == [False, True] and ensure_month()[1] == "ready"


def test_historical_patterns_match_research_contract(market):
    _, window = market
    month = research.monthly_series(None)
    masks = research.patterns(window.close, window.volume)
    assert {k: int(m.sum()) for k, m in masks.items()} == research.screen(month)["counts"]
    with pytest.raises(ValueError):
        research.patterns(window.close[:, :-1], window.volume)
    window.close[0, 0] = float("nan")
    with pytest.raises(ValueError):
        research.patterns(window.close, window.volume)


def test_watch_filter_uses_actual_watchlist(market):
    from stock_monitor.db import get_db
    cache.store("research:month", 600, research.monthly_series(None))
    url = "/opportunities/screen?watching=true"
    assert client.get(url).json()["total"] == 0
    with get_db() as db:
        db.execute("INSERT INTO watchlist(symbol, name, added_at) VALUES ('600000', '示例', '2026-11-15')")
    data = client.get(url).json()
    assert [r["symbol"] for r in data["rows"]] == ["600000"]
    assert data["counts"] == {"swing": 1, "shrink": 1, "stable": 1, "breakout": 0}


def test_warm_page_embeds_only_matching_default_results(market):
    import json
    import re

    cache.store("research:month", 600, research.monthly_series(None))
    for url, expected in [("/opportunities", 3), ("/opportunities?mode=shrink", 1),
                          ("/opportunities?mode=breakout", 2), ("/opportunities?q=测试", None),
                          ("/opportunities?mode=bogus", None), ("/opportunities?still=true", None)]:
        html = client.get(url).text
        match = re.search('<script type="application/json" id="firstScreen">(.+?)</script>', html)
        payload = json.loads(match[1]) if match else None
        if expected is None:
            assert payload is None
        else:
            assert payload["total"] == expected
            assert len(payload["rows"]) == expected


def test_month_rolls_at_close_only(market, monkeypatch):
    snapshot, _ = market
    month = research.monthly_series(None)
    cache.store("research:month", 600, month)
    cache.store("listings:market", 120, {**snapshot, "date": "2026-11-22"})
    monkeypatch.setattr(history, "cutoff", lambda: "2026-11-21")
    sig = research.signals(symbol="600001")
    assert sig["day"] == "2026-11-21" and sig["dates"] == DATES
    monkeypatch.setattr(history, "cutoff", lambda: "2026-11-22")
    assert research.signals() is None
    assert cache.peek("research:month") is None


def test_newer_local_day_rejects_regressing_snapshot_before_sync(market, monkeypatch):
    monkeypatch.setattr(history, "expected_day", lambda snapshot: "2026-11-23")
    monkeypatch.setattr(history, "window", lambda *a, **kw: pytest.fail("过期快照不能触发同步"))
    with pytest.raises(ValueError, match="早于"):
        research.monthly_series(None)


def test_close_tolerance_and_nonfinite_prices(market):
    snapshot, _ = market
    snapshot["rows"][0]["f2"] += .005
    snapshot["rows"][1]["f2"] += .0051
    snapshot["rows"][2]["f2"] = float("nan")
    month = research.monthly_series(None)
    assert "600000" in month.indices
    assert "600001" not in month.indices and "600002" not in month.indices


def test_offline_market_error_does_not_claim_saved_history():
    def offline():
        raise ValueError("离线")

    cache.cached_fallback("listings:market", 15, offline, lambda: None)
    cache.store("retry:research:month", 30, True)
    response = client.get("/opportunities/screen")
    assert response.status_code == 503
    assert "快照" in response.json()["error"] and "已保存" not in response.json()["error"]


def test_old_membership_cannot_be_applied_to_newer_prices(market, monkeypatch):
    cache.store("research:month", 600, research.monthly_series(None))
    monkeypatch.setattr(research, "directions", lambda code: [{"code": code, "day": DATES[0]}])
    monkeypatch.setattr(research, "leaders", lambda code: {"day": DATES[0], "rows": [{"symbol": "600000"}]})
    response = client.get("/opportunities/screen?board=BK0001")
    assert response.status_code == 503


def test_home_counts_all_watch_symbols_and_links_to_exact_selection(market,monkeypatch):
    from stock_monitor.db import get_db
    from stock_monitor import monitor
    from stock_monitor.web import home
    snapshot,window=market
    cache.store("listings:market",600,snapshot)
    cache.store("listings:boards",600,[])
    cache.store("research:month",600,research.monthly_series(None))
    cache.store("market_overview",600,{"china":[],"overseas":[],"usdcny":None})
    monkeypatch.setattr(monitor,"in_window",lambda:False)
    monkeypatch.setattr(home.trading_days,"is_trade_date",lambda _:False)
    with get_db() as db:
        db.executemany("INSERT INTO watchlist(symbol, name, added_at) VALUES (?,?,?)",[(s,"示例",str(i)) for i,s in enumerate(window.symbols[:9])])
    response=client.get("/")
    vs_screen=client.get("/opportunities/screen?watching=true").json()
    context=home._home_data()
    assert context["signals"]["watch"]==vs_screen["counts"]
    assert context["signals"]["watch_n"]==9
    for mode,count in vs_screen["counts"].items():
        assert f'/opportunities?mode={mode}&amp;watching=true' in response.text
    assert len(context["focus"]["rows"])==5


def test_saved_close_can_prepare_patterns_before_live_market(market, monkeypatch):
    from datetime import datetime
    import json
    from stock_monitor.config import get_settings
    from stock_monitor.web.opportunity_routes import ensure_month
    from pathlib import Path
    snapshot, window=market
    day="2026-12-08"
    window.dates=(*window.dates[:-1],day)
    stamp=int(datetime.fromisoformat(day+"T15:00:00+08:00").timestamp())
    saved=dict(date=day,requested=len(snapshot["rows"]),rows=[dict(r,f3=1,f124=stamp) for r in snapshot["rows"]])
    path=Path(get_settings().db_path).parent/"close-market.json"
    path.write_text(json.dumps(saved))
    monkeypatch.setattr(history,"closed_days",lambda:[day])
    monkeypatch.setattr(listings,"market_snapshot",lambda:pytest.fail("已同步的形态展示不需要实时市场"))
    assert ensure_month()[0] is None
    deadline=monotonic()+2
    while not cache.peek("research:month") and monotonic()<deadline:
        sleep(.01)
    month, state=ensure_month()
    assert state=="ready" and month.dates[-1]==day
    assert not cache.peek("listings:market")
    for bad in (dict(saved,date="2026-12-07"),dict(saved,requested=9999),dict(saved,rows=[dict(r,f124=stamp+86400) for r in saved["rows"]])):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            research.monthly_series(None,sync=False)
    path.write_text("invalid")
    with pytest.raises(ValueError):
        research.monthly_series(None,sync=False)
