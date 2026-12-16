"""只用隔离测试库重放同一账户的两次盘后核验。"""

from copy import deepcopy
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from stock_monitor import db
from stock_monitor.config import get_settings
from stock_monitor.datasource import history, local, market
from stock_monitor.main import app

DAY = "2026-12-15"
DAYS = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", DAY]
AMOUNTS = [-1107527888, -372006864, -787126496, -1122873120, -172770288]
ASOF = DAY + " 22:46:10"


def timestamp(stamp):
    return datetime.fromisoformat(stamp).replace(tzinfo=local.CN).timestamp()


def snapshot():
    return {
        "stock": {
            "symbol": "600410",
            "evidence_day": DAY,
            "spot": {
                "source": "腾讯",
                "code": "600410",
                "price": 22.0,
                "quote_time": timestamp(DAY + " 16:14:41"),
            },
            "data_issues": ["无报价日资金流或同日主力净额冲突", "无可核验近七天个股新闻"],
            "fund_flow": None,
            "flow_summary": None,
        }
    }


@pytest.fixture
def prior(tmp_db, monkeypatch):
    monkeypatch.setattr(history, "closed_days", lambda: DAYS.copy())
    monkeypatch.setattr(db, "now", lambda: ASOF)
    snap = snapshot()
    stock = snap["stock"]
    stock["data_issues"] = []
    rows = [
        {
            "date": d,
            "source": "东财历史资金流",
            "main_net": v,
            "big_net": v,
            "huge_net": 0,
            "mid_net": 0,
            "small_net": -v,
            "secret": "discard",
        }
        for d, v in zip(DAYS, AMOUNTS)
    ]
    stock["fund_flow"], stock["flow_summary"] = market._flows(rows, {}, DAY)
    snap["audit"] = {"asof": DAY, "quality": "partial", "quote_time": DAY + " 16:14:41"}
    return snap


def save(snap, idx=359, stamp=DAY + " 22:24:10", symbol="600410", source="live", version="v1"):
    with db.get_db() as conn:
        conn.execute(
            "INSERT INTO analyses(id,symbol,decision,strategy_version,created_at,snapshot,source) VALUES(?,?,'pending',?,?,?,?)",
            (idx, symbol, version, stamp, db.dumps(snap), source),
        )


def test_earlier_same_account_daily_snapshot(prior):
    from stock_monitor import retained_flows as rf

    save(prior)
    current = snapshot()
    assert rf.restore(current)
    stock = current["stock"]
    assert stock["flow_summary"]["total"] == -3562304656
    assert [r["main_net"] for r in stock["fund_flow"]] == AMOUNTS
    assert stock["flow_reuse"]["analysis_id"] == 359 and "非实时" in rf.note(stock)
    assert "secret" not in str(stock) and "无可核验近七天个股新闻" in stock["data_issues"]
    assert not rf.restore(current)
    checked = market.verified_publications(current, datetime.fromtimestamp(timestamp(ASOF), local.CN))
    assert checked["stock"]["flow_summary"]["streak"] == -5
    checked["audit"] = {"quality": "partial", "flow_issues": ["summary"], "anchors": {}, "outlook": {}}
    save(checked, idx=363, stamp=ASOF)
    html = TestClient(app).get("/analysis/363").text
    assert "/analysis/359#fund-evidence" in html and "非实时" in html


def test_do_not_fill_existing_complete_or_mix_partial(prior):
    from stock_monitor import retained_flows as rf

    save(prior)
    assert not rf.restore(deepcopy(prior))
    current = snapshot()
    current["stock"]["fund_flow"], current["stock"]["flow_summary"] = market._flows(
        prior["stock"]["fund_flow"][-2:], {}, DAY
    )
    assert rf.restore(current) and current["stock"]["flow_summary"]["days"] == 5


@pytest.mark.parametrize(
    "bad",
    [
        "future",
        "intraday",
        "tomorrow",
        "yesterday",
        "backfill",
        "mock",
        "other",
        "calendar",
        "unreliable",
        "incomplete",
        "duplicate",
        "mismatch",
        "conflict",
        "split",
        "raw_conflict",
        "halted",
        "cached",
        "history",
        "quote",
        "wrongcode",
        "modified",
        "two",
        "nonfinite",
    ],
)
def test_refuse_unsafe_overlap(prior, bad, monkeypatch):
    from stock_monitor import retained_flows as rf

    current = snapshot()
    stock = prior["stock"]
    rows = stock["fund_flow"]
    opts = {}
    if bad == "future":
        opts["stamp"] = DAY + " 22:49:00"
    if bad == "intraday":
        stock["spot"]["quote_time"] = timestamp(DAY + " 14:59:59")
    if bad == "tomorrow":
        monkeypatch.setattr(db, "now", lambda: "2026-12-16 08:00:00")
    if bad == "yesterday":
        opts["stamp"] = "2026-12-14 22:00:00"
    if bad == "backfill":
        opts["source"] = "backfill"
    if bad == "mock":
        opts["version"] = "mock"
    if bad == "other":
        opts["symbol"] = "600411"
    if bad == "calendar":
        monkeypatch.setattr(history, "closed_days", lambda: DAYS[1:])
    if bad == "unreliable":
        rows[1]["source"] = "未经核验"
    if bad == "incomplete":
        rows.pop(0)
    if bad == "duplicate":
        rows[1]["date"] = rows[0]["date"]
    if bad == "mismatch":
        rows[2]["code"] = "000001"
    if bad in ("conflict", "split"):
        cur = deepcopy(rows[-1:])
        cur[0]["big_net" if bad == "split" else "main_net"] += 1
        current["stock"]["fund_flow"], current["stock"]["flow_summary"] = market._flows(cur, {}, DAY)
    if bad == "raw_conflict":
        current["stock"]["flow_conflict"] = True
    if bad == "halted":
        current["stock"]["halted"] = True
    if bad == "cached":
        stock["flow_reuse"] = {"analysis_id": 358}
    if bad == "history":
        current["as_of"] = DAY
    if bad == "quote":
        stock["spot"]["quote_time"] = timestamp(DAY + " 23:00:00")
    if bad == "wrongcode":
        current["stock"]["spot"]["code"] = "000001"
    if bad == "modified":
        stock["flow_summary"]["total"] += 1
    if bad == "two":
        another = deepcopy(prior)
        another["stock"]["fund_flow"][1]["big_net"] += 1
        save(another, idx=358)
    if bad == "nonfinite":
        rows[-1]["small_net"] = float("nan")
    save(prior, **opts)
    initial = deepcopy(current)
    assert not rf.restore(current)
    assert current == initial


def test_cross_account_rejected(prior, tmp_db, monkeypatch):
    from stock_monitor import retained_flows as rf

    save(prior)
    with monkeypatch.context() as other:
        other.setenv("DB_PATH", str(tmp_db.with_name("other.db")))
        get_settings.cache_clear()
        db.init_db()
        assert not rf.restore(snapshot())
    get_settings.cache_clear()


def test_no_conflict_marker_for_missing_feed_and_strict_conflict(prior, monkeypatch):
    from stock_monitor import retained_flows as rf

    save(prior)
    spot = snapshot()["stock"]["spot"]
    data = {
        "spot": spot,
        "indicators": None,
        "profile": {},
        "market": {},
        "boards": {},
        "fund_flow": None,
        "news": None,
        "halted": False,
    }
    monkeypatch.setattr(
        market, "_optional", lambda sources, seconds: data if "spot" in sources else {"board": None}
    )
    fresh = market.stock_context("600410")
    assert not fresh.get("flow_conflict")
    assert rf.restore({"stock": fresh})
    data["fund_flow"] = prior["stock"]["fund_flow"]
    data["market"] = {"date": DAY, "rows": [{"f12": "600410", "f124": spot["quote_time"], "f62": 12345}]}
    blocked = market.stock_context("600410")
    assert blocked["flow_conflict"] and not blocked["fund_flow"]
    assert not rf.restore({"stock": blocked})
    data["fund_flow"] = [dict(data["fund_flow"][-1], date="2026-12-16")]
    data["market"] = {}
    blocked = market.stock_context("600410")
    assert blocked["flow_conflict"] and not rf.restore({"stock": blocked})


def test_live_analysis_uses_legacy_rows_once_without_database_changes(prior, monkeypatch):
    from types import SimpleNamespace

    from stock_monitor import analyzer, evidence

    from tests.ai_reply import plan_reply as reply

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(timestamp(ASOF), tz)

    prior["stock"]["flow_summary"].pop("calendar")
    prior["stock"]["spot"]["price_basis"] = "收盘报价"
    save(prior)
    calls = []

    def offline(system, prompt, raw, **kwargs):
        calls.append(prompt)
        return reply(
            second="main_streak_5_neg",
            invalid_if={"kind": "close_below", "price": 20},
        ), []

    fresh = snapshot()
    fresh["stock"]["indicators"] = {"date": DAY, "price": 22.0, "ma20": 23.15}
    monkeypatch.setattr(analyzer, "full_snapshot", lambda symbol: fresh)
    monkeypatch.setattr(analyzer, "chat_llm_agentic", offline)
    monkeypatch.setattr(analyzer, "datetime", Clock)
    monkeypatch.setattr(analyzer, "time", SimpleNamespace(time=lambda: timestamp(ASOF)))
    monkeypatch.setattr(analyzer.stock, "analysis_day", lambda now: DAY)
    monkeypatch.setattr(analyzer.listings, "last_close", dict)
    monkeypatch.setattr(evidence, "build", lambda *args: {"available": False})
    record = analyzer._prepare_analysis("600410", "v1", [])
    assert record["decision"] == "hold" and record["snapshot"]["stock"]["flow_reuse"]["analysis_id"] == 359
    assert len(calls) == 1 and "非实时" in calls[0] and "#359" in calls[0]
    with db.get_db() as conn:
        rows = conn.execute("SELECT decision,snapshot FROM analyses").fetchall()
    assert len(rows) == 1 and rows[0]["decision"] == "pending" and db.loads(rows[0]["snapshot"]) == prior


def test_old_pending_links_earlier_evidence_without_retroactive_reuse(prior):
    prior["stock"]["flow_summary"].pop("calendar")
    save(prior)
    missing = snapshot()
    missing["audit"] = {
        "asof": DAY,
        "quality": "partial",
        "anchors": {},
        "outlook": {},
        "flow_issues": ["reasons"],
    }
    save(missing, idx=363, stamp=ASOF)
    save(prior, idx=366, stamp=DAY + " 23:41:00")
    html = TestClient(app).get("/analysis/363").text
    assert "/analysis/359#fund-evidence" in html and "同日较早记录" in html
    assert "/analysis/366" not in html and "-35.62" not in html
    with db.get_db() as conn:
        row = conn.execute("SELECT decision,snapshot FROM analyses WHERE id=363").fetchone()
        assert row["decision"] == "pending" and db.loads(row["snapshot"]) == missing
