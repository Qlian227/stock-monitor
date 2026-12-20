"""做 T 证据、交易顺序、账户和模拟边界。"""

from datetime import datetime, timedelta

import pytest

from stock_monitor import intraday as t
from stock_monitor import monitor, t_ledger, t_reason, t_replay, t_tape
from stock_monitor import t_market as m
from stock_monitor.datasource import kline, stock
from stock_monitor.db import get_db
from stock_monitor.web import routes
from tests.test_intraday import _fake_request
from tests.test_intraday_sources import holding as holding
from tests.test_intraday_sources import proposal, setup_model, spot
from tests.test_t_market import path


@pytest.fixture
def plan(holding, monkeypatch):
    monkeypatch.setattr(t_ledger, "today", t.today)
    monkeypatch.setattr(t_ledger, "now", lambda: "2026-12-17 12:38:00")
    return t.generate_plan("600410")


@pytest.mark.parametrize(
    "patch",
    [
        {"condition": "已经发现主力资金流入"},
        {"condition": "回落到七元以下"},
        {"condition": "回到20元再卖"},
        {"condition": "建议立即卖出股票"},
        {"condition": "市场已经放量"},
        {"condition": "下沿支撑仍有效"},
        {"condition": "今日涨停百分之十"},
        {"implication": "资金流入保证继续上涨"},
        {"date": "伪造时间"},
        {"condition": False},
        {"condition": "低"},
        {"condition": float("nan")},
    ],
)
def test_hypothesis_guard(patch):
    v = proposal("wait")
    v["scenario"].update(patch)
    with pytest.raises(ValueError):
        t_reason.verify(dict(low=None, facts={"price": "q", "time": "h"}), v)


@pytest.mark.parametrize("result", [False, None, "true", 1, {}, [], 0.9])
def test_audit_cannot_be_coerced(holding, monkeypatch, result):
    setup_model(monkeypatch)

    def run(cfg, usage, name, *args):
        if name == "assess_plan":
            return proposal()
        return {"grounded": True, "coherent": result, "safe": True}

    monkeypatch.setattr(t_reason.ai_structured, "request", run)
    with pytest.raises(t.PlanUnavailable):
        t.generate_plan("600410")
    assert not t.active_plans()


def test_clock_refresh_and_cost_invariance(holding, monkeypatch):
    calls = setup_model(monkeypatch, "wait")
    initial = t.generate_plan("600410")
    noon = holding.replace(hour=13, minute=12)
    monkeypatch.setattr(stock, "_now", lambda: noon)
    monkeypatch.setattr(kline, "fetch_spot", lambda code: spot(noon))
    after = t.generate_plan("600410")
    assert len(calls) == 4 and initial["revision"] != after["revision"]
    with get_db() as db:
        db.execute("update watchlist set cost_price=100")
    changed = t.generate_plan("600410")
    assert changed["facts"] == after["facts"] and changed["cost"] == 100
    assert not t.active_plans()


def test_auto_budget_and_failures(tmp_db):
    assert t._reserve("600410", "2026-12-17", 30) == 1
    assert not t._reserve("600410", "2026-12-17", 45)
    assert t._reserve("600410", "2026-12-17", 160) == 2
    assert not t._reserve("600410", "2026-12-17", 190)


@pytest.mark.parametrize(
    "first,last,side,expected",
    [(21, 21.4, "buy", 68), (21.4, 21, "sell", 68), (21, 21.02, "buy", -8)],
)
def test_real_pairing(plan, first, last, side, expected):
    token = plan["revision"]

    def add():
        t_ledger.record("600410", token, 0, side, 200, first, 6, 6, 800)

    add()
    row = t_ledger.pending("600410", t.today())
    assert row and t_ledger.target(row) == (21.07 if side == "buy" else 21.33)
    with pytest.raises(ValueError):
        add()
    opposite = "sell" if side == "buy" else "buy"
    with pytest.raises(ValueError):
        t_ledger.record("600410", token, row["id"], side, 200, last, 6, 6, 800)
    with pytest.raises(ValueError):
        t_ledger.record("600410", token, row["id"], opposite, 300, last, 6)
    t_ledger.record("600410", token, row["id"], opposite, 200, last, 6)
    out = t_ledger.records()[0]
    assert out["net"] == expected and out["improvement"] == expected / 800
    assert t_ledger.summary()["done"] == 1
    assert not t_ledger.pending("600410", t.today())
    with pytest.raises(ValueError):
        t_ledger.record("600410", token, row["id"], side, 800, first, 5, 5, 800)
    assert not t.today_events()
    assert "实际成交复盘" in routes.review(_fake_request()).body.decode()


def test_cash_and_friction(plan):
    v = t_ledger.preview(plan, 100, 100, 0, 15, 2)
    assert v["net"] < 0 and not v["enough"]
    with pytest.raises(ValueError):
        t_ledger.preview(plan, 200, 100, 30000, 0, 0)
    with pytest.raises(ValueError):
        t_ledger.preview(plan, 50, 100, 30000, 0, 0)


@pytest.mark.parametrize("price", [-1, 0, float("inf"), float("nan"), 12.001, 99, True])
def test_bad_first_fill(plan, price):
    with pytest.raises(ValueError):
        t_ledger.record("600410", plan["revision"], 0, "sell", 100, price, 5, 5, 800)
    assert t_ledger.records() == []


def test_no_pair_from_alert_and_no_stale_input(holding, monkeypatch):
    at = holding.replace(hour=13, minute=11)
    monkeypatch.setattr(stock, "_now", lambda: at)
    monkeypatch.setattr(kline, "fetch_spot", lambda code: spot(at))
    monkeypatch.setattr(t, "now", lambda: "2026-12-17 13:11:00")
    p = t.generate_plan("600410")

    def update(px, clock):
        return t.watch_cycle({"600410": spot(clock, price=px)}, now_cn=clock)

    assert not t.watch_cycle(
        {"600410": {"price": p["low"], "quote_time": 12}}, now_cn=at
    )
    assert update(p["low"], at)[0]["event_type"] == "observe_low"
    assert not update(p["low"], at)
    assert (
        update(m.money(p["low"] + 0.01), at + timedelta(minutes=5))[0]["event_type"]
        == "turn"
    )
    assert not t_ledger.records()
    assert t.t1_stats()["n_events"] == 0


def test_second_leg_not_an_execution(plan):
    t_ledger.record("600410", plan["revision"], 0, "buy", 200, 21, 6, 6, 800)
    at = datetime(2026, 12, 17, 13, 5, tzinfo=monitor.CN)
    hit = t.watch_cycle({"600410": spot(at, price=21.07)}, now_cn=at)
    assert hit[0]["event_type"] == "paired"
    assert not t.watch_cycle({"600410": spot(at, price=21.07)}, now_cn=at)
    assert t_ledger.summary()["done"] == 0


def test_clock_and_tape():
    tc = {
        "data": [
            "0930 20 20 40000",
            "0935 20 25 50000",
            "0940 20 32 64000",
            "1505 100 99 66666",
        ]
    }
    assert t_tape.parse_tc(tc, "600410", 5) == [m.Bar(5, 20, 2500, 50000)]
    assert t_tape.slot("1130") == 120 and not t_tape.slot("1300")
    assert t_tape.slot("1305") == 125 and t_tape.slot("1500") == 240
    assert not t_tape.slot("1505")
    with pytest.raises(ValueError):
        m.validate(path(n=6)[1:])
    with pytest.raises(ValueError):
        m.validate(path(n=6) + [m.Bar(35, 20, 10, 100)])
    with pytest.raises(ValueError):
        m.study(20, 20, (18, 22), path(n=8), [path()] * 2)


@pytest.mark.parametrize(
    "price,bounds",
    [(0, (18, 22)), (23, (18, 22)), (20, (18, 20)), (20, (18, 23)), (20, (19.001, 22))],
)
def test_bounds(price, bounds):
    with pytest.raises(ValueError):
        m.check_limits(price, 20, bounds)


@pytest.mark.parametrize("n,px", [(45, 20), (47, 20), (48, 20), (28, 18), (30, 22)])
def test_no_levels_for_close_or_limit(n, px):
    p = m.study(px, 20, (18, 22), path(n=n), [path()] * 4)
    assert p["reason"] and all(p[k] is None for k in ("low", "high", "stop", "ceiling"))
    assert t_reason.choices(p) == ("wait",)


@pytest.mark.parametrize("side", ["long", "reverse"])
def test_market_needs_direction_and_turn(side):
    p = dict(
        low=19.9,
        high=20.1,
        anchor=20,
        stop=19.8,
        ceiling=20.2,
        minute=210,
        limits=[18, 22],
    )
    prices = [19.9, 19.94, 19.93, 20.12, 20.09, 20]

    def go(prices):
        return t_replay.simulate(
            p,
            [
                m.Bar(
                    210 + i * 5,
                    x if side == "long" else m.money(40 - x),
                    100 * i,
                    2000 * i,
                )
                for i, x in enumerate(prices, 1)
            ],
            stance=side,
        )

    result = go(prices)
    assert result["entry_minute"] == 225 and result["exit_minute"] == 235
    assert result["net"] == 18
    assert go([19.9, 19.89, 19.86, 19.87, 19.85, 19.84])["state"] == "no_turn"
    assert go([19.9, 19.94, 19.93, 19.95, 19.95, 19.97])["state"] == "open"
    assert go([19.8] * 6)["state"] == "invalid"


def test_failed_refresh_freezes_old_alert(holding, plan, monkeypatch):
    afternoon = holding.replace(hour=13, minute=20)
    monkeypatch.setattr(stock, "_now", lambda: afternoon)
    with pytest.raises(t.PlanUnavailable):
        t.generate_plan("600410")
    assert t.get_plan("600410")["status"] == "unverified"
    assert not t.active_plans()


def test_http_roundtrip(plan, monkeypatch):
    from starlette.testclient import TestClient

    from stock_monitor.main import app
    from stock_monitor.web import routes

    monkeypatch.setattr(
        routes,
        "_watchlist_rows",
        lambda: (
            [dict(symbol="600410", name="测试", cost_price=22, quantity=800)],
            False,
        ),
    )
    c = TestClient(app)
    base = "/watchlist/600410/"
    token = plan["revision"]
    shared = dict(token=token, qty=200, sellable=800)
    v = c.post(base + "tcalc", data=dict(shared, fees="8", slip="2", cash="10000"))
    assert v.status_code == 200 and "预计净差" in v.text
    v = c.post(
        base + "tfill",
        data=dict(
            shared, version=0, side="sell", fee="6", estimate2="6", price="21.40"
        ),
    )
    assert v.status_code == 200 and "已登记首笔" in v.text and "21.33" in v.text
    key = t_ledger.pending("600410", t.today())["id"]
    v = c.post(
        base + "tfill",
        data=dict(token=token, qty=200, version=key, side="buy", fee="6", price="21"),
    )
    assert v.status_code == 200 and "已配对净差 68" in v.text
    assert "实际成交复盘" in c.get("/review").text


def test_wrong_or_late_minute_cannot_be_used():
    from types import SimpleNamespace

    current = path(n=9)
    prior = path()
    dates = ["2026-12-10", "2026-12-11", "2026-12-14"]
    tapes = {day: prior for day in dates}
    tapes["2026-12-15"] = current
    daily = SimpleNamespace(
        tail=lambda n: SimpleNamespace(
            itertuples=lambda: [
                SimpleNamespace(date=day, close=prior[-1].price, low=18, high=22)
                for day in dates
            ]
        )
    )
    spot = dict(price=20, prev_close=20, low=19, high=21)
    args = [tapes, "2026-12-15", 45, daily, spot, (18, 22), "mock"]
    t_tape.checked(*args)
    with pytest.raises(ValueError):
        t_tape.checked(*[tapes, "2026-12-15", 40, *args[3:]])
    with pytest.raises(ValueError):
        t_tape.checked(*[tapes, "2026-12-15", 50, *args[3:]])
    with pytest.raises(ValueError):
        t_tape.checked(
            *[tapes, "2026-12-15", 45, daily, dict(spot, high=20), *args[5:]]
        )
    tapes[dates[0]] = path(19.9)
    with pytest.raises(ValueError):
        t_tape.checked(*args)


def test_backtest_only_sees_prefix_and_earlier_days(monkeypatch):
    real = m.study
    seen = []

    def guard(px, prev, limits, bars, prior):
        assert px == bars[-1].price and bars[-1].minute == len(bars) * 5
        assert len(bars) <= 42 and all(day[-1].minute == 240 for day in prior)
        seen.append(len(bars))
        return real(px, prev, limits, bars, prior)

    monkeypatch.setattr(m, "study", guard)
    t_replay.replay(path(), [path()] * 4, 20, (18, 22))
    assert seen and seen[0] == 3


def test_current_entry_date_prevents_using_new_stock(plan):
    with get_db() as c:
        c.execute("UPDATE watchlist SET entry_date='2026-12-17'")
    with pytest.raises(ValueError):
        t_ledger.preview(plan, 200, 800, 5000, 10, 0)
    with pytest.raises(ValueError):
        t_ledger.record("600410", plan["revision"], 0, "buy", 200, 21, 5, 5, 800)
