"""个股研究从找股票到检查证据和风险的离线验收。"""

import json
from datetime import date, timedelta

import pandas as pd
import pytest

from tests.ai_reply import plan_reply as reply
from fastapi.testclient import TestClient

from stock_monitor import analyzer, cache, db, instruments
from stock_monitor.datasource import listings, stock
from stock_monitor.indicators import indicators_snapshot
from stock_monitor.main import app
from stock_monitor.web import routes

client = TestClient(app)


@pytest.fixture
def universe(tmp_db, monkeypatch):
    cache.invalidate()
    listings.directory_path().write_text(
        json.dumps({"stocks": {"600519": ["贵州茅台", "gzmt"], "600520": ["示例", "sl"]}})
    )
    rows = [
        {"f12": "600519", "f14": "贵州茅台", "f100": "白酒Ⅱ", "f2": 12.9, "f3": 2, "f109": 12, "f110": 15},
        {"f12": "600520", "f14": "示例", "f100": "白酒Ⅱ", "f2": 100, "f3": 1, "f109": 6, "f110": 19},
    ]
    cache.store("listings:market", 120, {"date": "2026-09-30", "rows": rows})
    with db.get_db() as conn:
        conn.execute("INSERT INTO watchlist(symbol,name,added_at) VALUES ('562590', '示例ETF','2026-08-07')")
    yield
    cache.invalidate()


def sample(n=30):
    df = pd.DataFrame(
        [
            dict(
                date=(date(2026, 9, 30) - timedelta(days=i)).isoformat(),
                open=12.7,
                close=12.9 - i / 100,
                high=13,
                low=10,
                volume=100,
            )
            for i in range(n - 1, -1, -1)
        ]
    )
    df.attrs["source"] = "test"
    return df


def test_search_cards(universe, monkeypatch):
    monkeypatch.setattr(stock, "fetch_name", lambda *_: pytest.fail("不应同步访问外网"))
    for q in ("gzmt", "茅台", "SH600519", "GzMt", "60051", "白酒"):
        assert client.get("/symbols", params={"q": q}).json()["rows"][0]["symbol"] == "600519"
    assert client.get("/symbols", params={"q": "ETF"}).json()["rows"][0]["watching"]
    assert not instruments.search("不可能存在", {})
    assert client.get("/stock/shxx!abc").status_code == 422
    assert client.get("/stock/600519").status_code == 200
    assert client.get("/stock").status_code == 200
    response = client.post(
        "/watchlist/add", data={"symbol": "600519"}, headers={"accept": "application/json"}
    )
    assert response.json()["name"] == "贵州茅台"
    for bad in ["shabcd12", "１２３４５６", "/../ab"]:
        with pytest.raises(ValueError):
            stock.normalize_symbol(bad)


@pytest.mark.parametrize(
    "bad",
    [
        ("NaN", "100", ""),
        ("10", "-5", ""),
        ("11", "0.2", ""),
        ("x", "x", ""),
        ("11", "100", "2099-01-02"),
        ("11", "100", "2026-02-31"),
        ("inf", "100", ""),
    ],
)
def test_reject_bad_holdings_without_mutation(universe, bad):
    def submit(values):
        return client.post(
            "/watchlist/562590/holding",
            data=dict(zip(("cost_price", "quantity", "entry_date"), values)),
            follow_redirects=False,
        ).headers["location"]

    assert "msg=" in submit(("0.996", "500", "2025-01-09"))
    assert "err=" in submit(bad)
    with db.get_db() as conn:
        r = conn.execute(
            "SELECT cost_price,quantity,entry_date FROM watchlist WHERE symbol='562590'"
        ).fetchone()
    assert tuple(r) == (0.996, 500, "2025-01-09")


def test_do_not_promote_trial_or_backfill(universe, monkeypatch):
    monkeypatch.setattr(analyzer, "default_version", lambda: "v1")
    with db.get_db() as conn:
        for v, source, day in [
            ("v1", "live", "2026-08-02"),
            ("v1", "backfill", "2026-09-01"),
            ("v2", "live", "2026-09-03"),
            ("mock", "live", "2026-09-05"),
            ("v1", "live", "2026-07-01"),
        ]:
            conn.execute(
                """INSERT INTO analyses(symbol,decision,source,strategy_version,created_at)
                         VALUES ('562590','hold',?,?,?)""",
                (source, v, day),
            )
    assert routes._latest_analysis_map()["562590"]["created_at"] == "2026-08-02"


def test_indicators_for_short_history_no_fake_ma_or_infinite_volume():
    df = sample()
    df.loc[:28, "volume"] = 0
    result = indicators_snapshot(df)
    assert result["ma60"] is None and result["volume_ratio"] is None
    json.dumps(result, allow_nan=False)
    df.loc[28, "close"] = 0
    assert indicators_snapshot(df) is None


def test_local_evidence_with_short_history_and_ranks(universe, monkeypatch):
    from stock_monitor import dossier

    monkeypatch.setattr(stock, "closed_daily", lambda *a, **k: sample())
    facts = dossier.facts("600519")
    assert facts["technical"]["ma60"] is None
    assert len(facts["bars"]) == 30 and facts["bars"][-1]["date"] == "2026-09-30"
    assert facts["peers"]["rank5"] == 1 and facts["peers"]["rank20"] == 2
    assert facts["peers"]["n5"] == 2 and facts["peers"]["gap5"] == 3
    json.dumps(facts, allow_nan=False)


def test_historical_decision_cannot_call_live_tools(monkeypatch):
    from tests.test_analyzer import fake_snapshot

    snap = fake_snapshot()
    snap["as_of"] = snap["stock"]["indicators"]["date"]
    snap["stock"]["spot"]["date"] = snap["as_of"]
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **k: pytest.fail("不允许用今日资料回填历史"))
    calls = []

    def answer(system, user, **kw):
        calls.append(system + user)
        return reply(confidence=0.51)

    monkeypatch.setattr(analyzer, "chat_llm", answer)
    r = analyzer.analyze_snapshot(snap)
    assert r["snapshot"]["tool_calls"] == [] and snap["as_of"] in calls[0]


def test_no_model_cost_without_price(monkeypatch):
    from tests.test_analyzer import fake_snapshot

    snap = fake_snapshot()
    snap["stock"]["indicators"] = None
    snap["stock"]["spot"] = None
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a: pytest.fail("无有效价格不应调用模型"))
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snap)


def test_delayed_market_does_not_freeze_peer_and_pattern_sections(universe, monkeypatch):
    from stock_monitor import research
    from stock_monitor.web import stock_routes

    market = cache.peek("listings:market")
    market["rows"].append({"f12": "600888", "f14": "*ST示例", "f100": "白酒Ⅱ", "f109": 90})
    raw = sample()
    cache.invalidate()
    monkeypatch.setattr(stock, "closed_daily", lambda s: raw)
    monkeypatch.setattr(stock_routes, "ensure_month", lambda: (None, "loading"))

    def read(key, populate):
        if key.startswith("stock:"):
            return populate(), "ready"
        return cache.peek(key), "ready" if cache.peek(key) else "loading"

    monkeypatch.setattr(stock_routes.live, "read", read)
    data = client.get("/stock/600519/facts").json()["data"]
    assert data["pending"] and not data["peers"]
    cache.store("listings:market", 120, market)
    aligned = {
        "day": raw.date.iloc[-1],
        "covered": True,
        "dates": tuple(raw.date.tail(21)),
        "rows": [{"flags": ["冲高回撤"]}],
    }
    monkeypatch.setattr(research, "signals", lambda _: aligned)
    monkeypatch.setattr(stock_routes, "ensure_month", lambda: ({}, "ready"))
    data = client.get("/stock/600519/facts").json()["data"]
    assert data["peers"]["n5"] == 2 and data["peers"]["rank5"] == 1
    assert data["signals"] == aligned["rows"] and data["covered"] and not data["pending"]
    aligned["dates"] = ("2026-09-30",)
    assert not client.get("/stock/600519/facts").json()["data"]["signals"]


def test_cached_market_wins_over_temporary_single_quote_failure(universe, monkeypatch):
    cache.store("retry:stock:quote:600519", 30, True)
    monkeypatch.setattr(stock, "fetch_spot", lambda *a: pytest.fail("不应该再查单股"))
    response = client.get("/stock/600519/quote")
    assert response.status_code == 200
    assert response.json()["data"]["price"] == 12.9


def test_search_index_replaced_with_market_and_directory(universe):
    from stock_monitor import instruments

    assert instruments.search("白酒", {"600520": "示例"})[0]["symbol"] == "600520"
    assert instruments.search("白酒", {})[0]["symbol"] == "600519"
    assert instruments.search("gzmt", {})[0]["name"] == "贵州茅台"
    cache.store(
        "listings:market",
        120,
        {"date": "2026-10-08", "rows": [{"f12": "600519", "f14": "更新名称", "f100": "新行业"}]},
    )
    assert instruments.search("新行业", {})[0]["name"] == "更新名称"
    assert not instruments.search("白酒", {})
    listings.directory_path().write_text(
        json.dumps({"stocks": {"600519": ["更新名称", "gxmc"], "600520": ["示例", "sl"]}})
    )
    assert instruments.search("GXMC", {})[0]["symbol"] == "600519"
    assert not instruments.search("gzmt", {})
    assert instruments.search("600520", {})[0]["name"] == "示例"
    assert instruments.search("ETF", {"562590": "示例ETF"})[0]["watching"]


def test_market_time_validated_for_home_and_stock(universe, monkeypatch):
    from datetime import datetime
    from stock_monitor import dossier, quotes
    from stock_monitor.web import home

    now = datetime.fromisoformat("2026-12-11T10:15:00+08:00")
    monkeypatch.setattr(quotes, "_now", lambda: now)
    monkeypatch.setattr(home.live, "read", lambda *a, **k: (None, "failed"))

    def market(offset):
        return {
            "date": "2026-12-11",
            "rows": [
                {"f12": "562590", "f14": "示例ETF", "f2": 2.3, "f3": 2, "f124": int(now.timestamp()) + offset}
            ],
        }

    for offset, stale in [(-86400, True), (-1800, True), (-15, False)]:
        sample = market(offset)
        row = home._focus(sample)["rows"][0]
        assert row["old"] is stale and row["price"] == 2.3
        assert dossier.market_quote("562590", sample)["stale"] is stale
    assert home._focus(market(60))["rows"][0]["price"] is None
    assert dossier.market_quote("562590", market(60)) is None
    assert dossier.market_quote("562590", {"date": "2026-12-12", "rows": market(-15)["rows"]}) is None


def test_missing_market_turnover_is_not_zero(universe):
    from stock_monitor.web import home

    def breadth(*values):
        return home._distribution({"date": "2026-12-11", "rows": [{"f3": 1, "f6": v} for v in values]})

    data = breadth(None, "-", float("nan"))
    assert data["turnover"] is None and data["n_amount"] == 0
    data = breadth(None, 0, 200000000)
    assert data["turnover"] == 2 and data["n_amount"] == 2 and data["n"] == 3


def test_last_watch_price_beats_invalid_market_timestamp(universe, monkeypatch):
    from datetime import datetime
    from stock_monitor import quotes
    from stock_monitor.web import home

    now = datetime.fromisoformat("2026-12-11T10:15:00+08:00")
    monkeypatch.setattr(quotes, "_now", lambda: now)
    market = {
        "date": "2026-12-11",
        "rows": [{"f12": "562590", "f14": "示例ETF", "f2": 1.3, "f3": 0, "f124": int(now.timestamp()) + 2}],
    }
    snapshot = {
        "quotes": {"562590": {"quote_time": int(now.timestamp()) - 20, "price": 2.3, "pct_change": 1.45}}
    }
    cache.store(quotes.key(["562590"]), 30, snapshot)
    monkeypatch.setattr(home.live, "read", lambda *a, **k: (snapshot, "ready"))
    row = home._focus(market)["rows"][0]
    assert row["price"] == 2.3 and row["old"] is False
