"""自选提醒。所有触发都由带交易时间的合成报价驱动。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from stock_monitor import alerts, cache, monitor, quotes, scheduler, trading_days
from stock_monitor.db import get_db
from stock_monitor.main import app
from stock_monitor.web import routes

TIME = datetime(2026, 12, 11, 10, 20, tzinfo=ZoneInfo("Asia/Shanghai"))
CODE = "600519"


@pytest.fixture
def client(tmp_db, monkeypatch):
    with get_db() as db:
        db.execute("INSERT INTO watchlist (symbol, name, added_at) VALUES (?, '示例', '2026-12-01')", (CODE,))
    cache.invalidate()
    cache.store("boards", 600, {})
    cache.store("page:halted", 600, set())
    monkeypatch.setattr(routes, "_warm_async", lambda *args: None)
    yield TestClient(app)  # 不触发 lifespan。
    cache.invalidate()


def tick(price=10, *, now=TIME, **kwargs):
    quote = {"price": price, "pct_change": 5, "high": 12.5, "quote_time": int(now.timestamp()), **kwargs}
    return monitor.evaluate({CODE: quote}, "测试行情", now=now)


def save(client, enabled=True, **values):
    return client.put(f"/monitor/rules/{CODE}", json={"values": values, "enabled": enabled})


def test_save_and_event_details(client):
    assert not monitor.has_rules()
    assert save(client, above=10, below=9, rise=5, fall=5, drawdown=20).status_code == 200
    assert monitor.has_rules()
    assert tick() == 3
    assert tick(9, pct_change=-5, now=TIME + timedelta(seconds=1)) == 2
    result = monitor.summary()
    assert result["active"] == 5 and result["unread"] == 5
    events = result["events"]
    assert {e["kind"] for e in events} == {"above", "below", "rise", "fall", "drawdown"}
    assert events[0]["name"] == "示例" and events[0]["source"] == "测试行情"
    assert events[0]["quote_time"] == int(TIME.timestamp()) + 1
    assert events[0]["read"] is False
    assert "20%" in next(e["text"] for e in events if e["kind"] == "drawdown")


def test_rules_validate_before_replacing(client):
    assert save(client, above=10).status_code == 200
    for invalid in ({"above": -1}, {"above": 10, "below": 11}, {"rise": True}, {"fall": 101},
                    {"drawdown": 0}, {"rise": "NaN"}, {"bad": 7}):
        assert save(client, **invalid).status_code == 422
    assert client.put("/monitor/rules/600000", json={"values": {"rise": 3}}).status_code == 404
    assert client.put("/monitor/rules/abc", json={"values": {}}).status_code == 422
    assert client.get("/monitor/state").json()["rules"][CODE]["values"] == {"above": 10}


def test_crossing_debounce_resume_and_daily_reset(client):
    save(client, above=10)
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(lambda _: tick(), range(12))) == 1
    # 修改其他规则不能让已命中规则重复触发。乱序的旧报价也不能解除命中状态。
    save(client, above=10, below=7)
    assert tick(9, now=TIME + timedelta(seconds=5), quote_time=TIME.timestamp() - 5) == 0
    assert tick(11, now=TIME + timedelta(minutes=5)) == 0
    assert tick(9, now=TIME + timedelta(minutes=6)) == 0
    assert tick(11, now=TIME + timedelta(minutes=7)) == 1
    assert tick(9, now=TIME + timedelta(minutes=8)) == 0
    assert tick(11, now=TIME + timedelta(minutes=9)) == 0
    assert tick(11, now=TIME + timedelta(days=3)) == 1
    assert monitor.summary()["unread"] == 3


def test_ignore_missing_delayed_off_hours_and_unusable_high(client):
    save(client, above=10, drawdown=10)
    for timestamp in (None, "n/a", TIME.timestamp() - 301, TIME.timestamp() + 1, 1e200):
        assert tick(quote_time=timestamp) == 0
    for now in (TIME + timedelta(days=1), TIME.replace(hour=12), TIME.replace(hour=17)):
        assert tick(now=now) == 0
    assert tick(now=TIME.replace(hour=13, minute=1), quote_time=TIME.replace(hour=12, minute=59).timestamp()) == 0
    for p in (float("nan"), float("inf"), "12", 0, -1):
        assert tick(p) == 0
    assert tick(halted=True) == 0
    assert tick(stale=True) == 0
    assert tick(high=9) == 1  # 价格仍可用，回撤不可算
    assert tick(now=TIME + timedelta(seconds=1), high=12) == 1
    assert monitor.summary()["unread"] == 2


def test_pause_remove_and_read_dont_drop_history(client):
    save(client, enabled=False, above=9)
    assert not monitor.has_rules() and tick() == 0
    save(client, above=9)
    assert tick() == 1
    first = monitor.summary()["events"][0]
    save(client, above=9, rise=1)
    assert tick(now=TIME + timedelta(seconds=10)) == 1
    # 点击全部已读的同时到达的新事件仍然未读。
    assert client.post("/monitor/events/read", json={"id": first["id"], "through": True}).status_code == 200
    assert monitor.summary()["unread"] == 1
    assert client.get(f"/monitor/events?before={first['id']+1}").json()["events"][0]["read"] is True
    last = monitor.summary()["events"][0]
    assert client.post("/monitor/events/read", json={"id": last["id"]}).status_code == 200
    assert monitor.summary()["unread"] == 0
    assert client.post(f"/watchlist/{CODE}/delete", follow_redirects=False).headers["location"] == "/monitor"
    assert tick() == 0 and not monitor.has_rules()
    assert len(monitor.summary()["events"]) == 2


@pytest.mark.parametrize(("hour", "minute"), [(11, 30), (15, 0)])
def test_close_tolerates_late_arrival_but_not_postmarket_stamp(client, hour, minute):
    close = TIME.replace(hour=hour, minute=minute)
    save(client, above=10)
    assert monitor.in_window(close + timedelta(seconds=300))
    assert not monitor.in_window(close + timedelta(seconds=301))
    assert tick(now=close + timedelta(seconds=1)) == 0
    assert tick(now=close + timedelta(seconds=300), quote_time=close.timestamp()) == 1
    assert tick(now=close + timedelta(seconds=301), quote_time=close.timestamp()) == 0


def test_session_edges(client):
    save(client, above=10)
    opening = TIME.replace(hour=9, minute=30)
    assert not monitor.in_window(opening - timedelta(seconds=1))
    assert tick(now=opening, quote_time=opening.timestamp() - 1) == 0
    assert tick(now=opening) == 1
    assert not monitor.in_window(opening.replace(hour=12))
    assert not monitor.in_window(opening + timedelta(days=1))


def test_quotes_and_scheduler_share_snapshot(client, monkeypatch):
    calls = []

    def source(symbols, **kwargs):
        calls.append(symbols)
        return {CODE: {"price": 10, "pct_change": 2, "high": 11, "quote_time": int(TIME.timestamp())}}

    evaluate = monitor.evaluate
    window = monitor.in_window
    monkeypatch.setattr(trading_days, "is_trade_date", lambda d: True)
    monkeypatch.setattr(quotes, "_now", lambda: TIME)
    monkeypatch.setattr(monitor, "in_window", lambda now=None, **kw: window(now or TIME, **kw))
    monkeypatch.setattr(monitor, "evaluate", lambda q, source: evaluate(q, source, now=TIME))
    monkeypatch.setattr(quotes.em, "batch_spot", source)
    scheduler.monitor_tick()
    assert calls == []
    save(client, above=10)
    scheduler.monitor_tick()
    assert calls == [[CODE]]
    assert client.get("/quotes").json()["quotes"][CODE]["price"] == 10
    assert calls == [[CODE]]
    assert client.post("/quotes/refresh").json()["ok"]
    assert len(calls) == 2
    events = client.get("/monitor/state").json()["events"]
    assert len(events) == 1 and events[0]["source"] == "东财"


def test_monitor_displays_strategy_alerts_and_real_positions(client):
    assert alerts.record_alert(kind="anomaly", title="测试策略命中率下滑", text="分组表现")
    response = client.post(f"/watchlist/{CODE}/holding",
                           data={"cost_price": "100", "quantity": "200"}, follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].startswith("/monitor")
    html = client.get("/monitor").text
    assert "测试策略命中率下滑" in html and "分组表现" in html
    assert f'action="/watchlist/{CODE}/tplan"' in html and f'href="/stock/{CODE}"' in html
    assert 'data-cost="100' in html and "200股" in html
    intraday = client.get("/intraday/events").json()
    state = client.get("/monitor/state").json()
    assert state["alerts"] == intraday["alerts"] and state["t_events"] == intraday["events"]


def test_context_updates_tech_and_sector_only(client):
    cache.store("boards", 600, {"行业": {"name": "行业", "pct_change": -1.23}})
    cache.store(f"ctx:{CODE}", 600, {"industry": "行业", "indicators": {
        "ma_bullish": True, "macd_cross": "golden", "volume_ratio": 2.3, "rsi14": 45}})
    result = client.get("/monitor/context").json()
    assert result["loading"] is False
    row = result["rows"][CODE]
    assert row["board"] == "行业" and row["board_pct"] == -1.23
    assert "转强" in row["tech"] and row["volume_ratio"] == 2.3
    assert "spot" not in row and "cost_price" not in row and "latest_analysis" not in row


def test_pause_resume_does_not_replay_a_continuous_hit(client):
    save(client, above=10)
    assert tick() == 1
    save(client, above=10, enabled=False)
    assert tick(now=TIME + timedelta(minutes=6)) == 0
    save(client, above=10)
    assert tick(now=TIME + timedelta(minutes=7)) == 0
    assert tick(9, now=TIME + timedelta(minutes=8)) == 0
    assert tick(now=TIME + timedelta(minutes=9)) == 1
