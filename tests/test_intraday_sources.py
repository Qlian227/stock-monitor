from datetime import datetime, timedelta

import httpx
import pytest

from stock_monitor import intraday, monitor, quotes, t_market, t_reason, t_tape
from stock_monitor.datasource import em, kline, stock
from stock_monitor.db import get_db
from stock_monitor.web import routes


def spot(when, **patch):
    return {
        "code": "600410",
        "price": 21.11,
        "prev_close": 22.12,
        "volume": 11000,
        "change": -1.01,
        "pct_change": -4.57,
        "quote_time": when.timestamp(),
        **patch,
    }


@pytest.fixture
def holding(tmp_db, monkeypatch):
    now = datetime(2026, 12, 17, 12, 38, tzinfo=monitor.CN)
    monkeypatch.setattr(stock, "_now", lambda: now)
    monkeypatch.setattr(intraday, "today", lambda: "2026-12-17")
    monkeypatch.setattr(intraday.analyzer, "llm_config", lambda: {"api_key": ""})
    import pandas as pd

    from tests.test_intraday import hist_df

    days = pd.bdate_range(end="2026-12-16", periods=30).strftime("%Y-%m-%d")
    monkeypatch.setattr(
        stock, "fetch_daily", lambda *a, **kw: hist_df(days, base=20.12, spread=1.0)
    )
    monkeypatch.setattr(intraday.history, "closed_days", lambda: ["2026-12-16"])

    def tape(symbol, spot, quoted, daily):
        def series(n, offset=0):
            return [
                t_market.Bar(
                    i * 5,
                    round(21.11 + (((i + offset) % 6) - 2) * 0.05, 2),
                    100 * i,
                    2111 * i,
                )
                for i in range(1, n + 1)
            ]

        n = t_tape.elapsed(quoted[11:16].replace(":", "")) // 5
        return (
            ((19.91, 24.33), series(n), [series(48, j) for j in range(4)]),
            "测试",
            list(days[-4:]),
        )

    monkeypatch.setattr(t_tape, "load", tape)
    with get_db() as c:
        c.execute(
            "INSERT INTO watchlist(symbol,name,cost_price,quantity,added_at) VALUES ('600410','测试',22,800,'2026-12-16')"
        )

    def down(*args, **kw):
        raise httpx.RemoteProtocolError(
            "Server disconnected without sending a response."
        )

    monkeypatch.setattr(em, "stock_spot", down)
    monkeypatch.setattr(em, "batch_spot", down)
    monkeypatch.setattr(kline, "fetch_spot", lambda code: spot(now.replace(minute=5)))
    return now


def test_dropped_primary_still_generates_exactly_one_dated_plan(holding, monkeypatch):
    r = routes.watchlist_tplan("600410")
    assert r.status_code == 303 and "err=" not in r.headers["location"]
    p = intraday.get_plan("600410")["plan"]
    assert p["quote_source"] == "腾讯" and "12:05" in p["quoted"]
    assert p["anchor"] == 21.11 and p["prev_close"] == 22.12
    assert "午间休市报价" in p["advice_text"]
    monkeypatch.setattr(kline, "fetch_spot", lambda _: pytest.fail("重复取价"))
    assert routes.watchlist_tplan("600410").headers["location"] == r.headers["location"]


@pytest.mark.parametrize(
    "bad",
    [
        {"code": "600156"},
        {"prev_close": 0},
        {"prev_close": -1},
        {"stale": True},
        {"halted": True},
        {"volume": 0},
        {"change": -2.0},
        {"pct_change": 4.57},
        {"price": float("nan")},
        {"quote_time": 1},
    ],
)
def test_wrong_or_stale_primary_not_used(holding, monkeypatch, bad):
    monkeypatch.setattr(em, "stock_spot", lambda code: spot(holding, **bad))
    plan = intraday.generate_plan("600410")
    assert plan["quote_source"] == "腾讯"


def test_never_substitute_last_close_for_today(holding, monkeypatch):
    monkeypatch.setattr(
        kline, "fetch_spot", lambda code: spot(holding - timedelta(days=1))
    )
    resp = routes.watchlist_tplan("600410")
    assert "err=" in resp.headers["location"] and intraday.get_plan("600410") is None


def test_auction_only_for_today_and_after_0925(holding, monkeypatch):
    now = holding.replace(hour=9, minute=26)
    monkeypatch.setattr(stock, "_now", lambda: now)
    monkeypatch.setattr(kline, "fetch_spot", lambda code: spot(now.replace(minute=25)))
    assert "竞价" in intraday.generate_plan("600410")["price_basis"]


def test_watcher_does_not_depend_on_same_broken_source(holding, monkeypatch):
    when = holding.replace(hour=13, minute=12)
    monkeypatch.setattr(stock, "_now", lambda: when)
    monkeypatch.setattr(kline, "fetch_spot", lambda s: spot(when))
    p = intraday.generate_plan("600410")
    monkeypatch.setattr(quotes, "_now", lambda: when)
    monkeypatch.setattr(
        kline, "batch_spot", lambda codes: {"600410": spot(when, price=p["low"])}
    )
    assert intraday.watch_cycle(now_cn=when)[0]["event_type"] == "observe_low"
    assert not intraday.watch_cycle(now_cn=when)


@pytest.mark.parametrize(
    "wrong",
    [
        {"plan": "L999"},
        {"plan": False},
        {"suitable": "false"},
        {"suitable": 1},
        {"quote": "昨日"},
        {"history": "price"},
        {"reason": "无依据的推断"},
        {"low": 44.5},
        {"high": True},
        {"high": "L2"},
    ],
)
def test_review_only_accepts_provenance_checked_fields(holding, monkeypatch, wrong):
    calls = setup_model(monkeypatch, patch=wrong)
    with pytest.raises(intraday.PlanUnavailable):
        intraday.generate_plan("600410")
    assert len(calls) == 1 and not intraday.active_plans()


def proposal(stance="long"):
    return {
        "signal": "price",
        "risk": "time",
        "stance": stance,
        "scenario": {"condition": "回落得到承接", "implication": "更可能回到均价附近"},
        "challenge": {
            "condition": "成交放大后继续走弱",
            "implication": "反弹空间可能不足",
        },
    }


def setup_model(monkeypatch, response="long", patch=None):
    monkeypatch.setattr(intraday.analyzer, "llm_config", lambda: {"api_key": "test"})
    calls = []

    def submit(cfg, usage, name, schema, system, data):
        assert cfg["single_attempt"] and not {"cost", "quantity"} & data.keys()
        calls.append(name)
        if name == "assess_plan":
            return {**proposal(response), **(patch or {})}
        return dict(grounded=True, coherent=True, safe=True)

    monkeypatch.setattr(t_reason.ai_structured, "request", submit)
    return calls


@pytest.mark.parametrize(
    "response,status", [("long", "active"), ("wait", "unsuitable")]
)
def test_same_day_clicks_share_review_and_recheck_holding(
    holding, monkeypatch, response, status
):
    from concurrent.futures import ThreadPoolExecutor

    calls = setup_model(monkeypatch, response)
    with ThreadPoolExecutor(max_workers=6) as executor:
        values = list(executor.map(intraday.generate_plan, ["600410"] * 8))
    assert len(calls) == 2 and all(v == values[0] for v in values)
    assert intraday.get_plan("600410")["status"] == status
    assert bool(intraday.active_plans()) == (response == "long")
    with get_db() as conn:
        conn.execute("update watchlist set quantity=900")
    assert not intraday.current_plan("600410")
    assert intraday.generate_plan("600410")["quantity"] == 900 and len(calls) == 4


def test_bad_review_never_activates_a_rule_plan(holding, monkeypatch):
    calls = setup_model(monkeypatch, "H200")
    result = routes.watchlist_tplan("600410")
    assert "err=" in result.headers["location"] and len(calls) == 1
    assert not intraday.get_plan("600410")


def test_position_change_while_reviewing_never_activates(holding, monkeypatch):
    setup_model(monkeypatch)

    def change(*a, **kw):
        with get_db() as conn:
            conn.execute("update watchlist set cost_price=33")
        return (
            proposal()
            if a[2] == "assess_plan"
            else dict(grounded=True, coherent=True, safe=True)
        )

    monkeypatch.setattr(t_reason.ai_structured, "request", change)
    assert "err=" in routes.watchlist_tplan("600410").headers["location"]
    assert not intraday.get_plan("600410")


def test_mismatched_history_skips_model(holding, monkeypatch):
    calls = setup_model(monkeypatch)
    monkeypatch.setattr(
        kline,
        "fetch_spot",
        lambda s: spot(holding, prev_close=22, change=-0.89, pct_change=-4.05),
    )
    assert "err=" in routes.watchlist_tplan("600410").headers["location"]
    assert not calls and not intraday.get_plan("600410")


def test_strict_tplan_provider_rejects_unrelated_or_duplicate_submission(
    holding, monkeypatch
):
    monkeypatch.setattr(
        intraday.analyzer,
        "llm_config",
        lambda: {
            "api_key": "fake-test-key",
            "base_url": "https://api.deepseek.com",
            "model": "deepseek-flash",
        },
    )
    attempts = []

    def post(cfg, payload):
        attempts.append(payload)
        assert cfg["single_attempt"] and cfg["base_url"].endswith("/beta")
        fn = payload["tools"][0]["function"]
        assert fn["strict"] and fn["name"] == "assess_plan"
        assert fn["parameters"]["properties"]["stance"]["enum"] == [
            "wait",
            "long",
            "reverse",
        ]
        assert "fake-test-key" not in str(payload)
        call = {
            "type": "function",
            "id": "one",
            "function": {
                "name": "assess_plan",
                "arguments": '{"plan":"rule","quote":"cost","history":"range"}',
            },
        }
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {"content": None, "tool_calls": [call, call]},
                }
            ]
        }

    monkeypatch.setattr(intraday.analyzer, "_post_chat", post)
    assert "err=" in routes.watchlist_tplan("600410").headers["location"]
    assert len(attempts) == 1 and not intraday.active_plans()
