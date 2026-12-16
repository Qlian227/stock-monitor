"""日线雷达、行业归档、事件研究与新仓模拟。所有测试使用合成数据。"""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_monitor import radar, tape
from stock_monitor.datasource import history, local
from stock_monitor.main import app
from stock_monitor.review import radar as replay
from stock_monitor.web import radar_routes


def fixture(n=20, days=40):
    dates = tuple(pd.bdate_range("2025-01-01", periods=days).strftime("%Y-%m-%d"))
    symbols = tuple(f"{i + 1:06}" for i in range(n))

    def arr(x):
        return np.full((n, days), float(x))

    return history.Panel(
        dates, symbols, arr(10), arr(10.5), arr(9.5), arr(10), arr(100000), arr(100_000_000), arr(10), arr(0)
    )


def snap(p, t=-1):
    day = p.dates[t]
    stamp = int(datetime.fromisoformat(day + " 15:00:01").replace(tzinfo=local.CN).timestamp())
    rows = [
        {
            "f12": code,
            "f14": "证券" + code,
            "f100": "银行" if i < 10 else "材料",
            "f124": stamp,
            "f2": float(p.close[i, t]),
            "f20": 1e8 * (i + 1),
        }
        for i, code in enumerate(p.symbols)
    ]
    return {
        "rows": rows,
        "requested": len(rows),
        "date": day,
        "source": "本地样本",
        "sampled_at": day + " 15:01:00",
    }


def test_crossing_and_causality():
    p = fixture()
    p.volume[0, 25:28] = [200000, 200001, 50000]
    p.volume[0, 29] = 160000
    p.close[0, 29] = 10.1
    p.pct_change[0, 29] = 1
    p.volume[1, 25] = 200000
    p.close[1, 25] = 9.8
    p.close[2, 25] = 10.1
    p.volume[2, 25] = 80000
    f = radar.features(p)
    assert list(f["masks"]) == list(radar.RULES)
    assert np.flatnonzero(f["masks"]["首日放量"][0]).tolist() == [25]
    assert np.flatnonzero(f["masks"]["首日缩量"][0]).tolist() == [27]
    assert f["masks"]["缩后再放"][0, 29]
    assert f["extra"]["放量破位"][1, 25] and f["extra"]["新高量减"][2, 25]
    cut = replace(
        p, dates=p.dates[:30], **{k: v[:, :30] for k, v in vars(p).items() if isinstance(v, np.ndarray)}
    )
    for group in ("masks", "extra"):
        for k, v in radar.features(cut)[group].items():
            np.testing.assert_array_equal(v, f[group][k][:, :30])


def test_missing_and_units():
    p = fixture()
    p.amount[0, -1] = 3e8
    p.volume[1, -1] = 2e5
    p.amount[1, -4] = np.nan
    p.high[2, -1] = p.low[2, -1] = 10
    p.previous[3, -1] = 9
    f = radar.features(p)
    assert f["masks"]["日线成交额观察"][0, -1] and not f["masks"]["首日放量"][0, -1]
    assert not f["pool"][1:4, -1].any()


def test_archive_does_not_backfill_and_resists_partial(tmp_db):
    p = fixture()
    s = snap(p)
    assert not radar.capture_members(dict(s, industry_day=p.dates[-2]))
    assert not radar.capture_members(dict(s, rows=s["rows"][:1]))
    early = [dict(r, f124=r["f124"] - 90) for r in s["rows"]]
    assert not radar.capture_members(dict(s, rows=early))
    assert radar.capture_members(s)
    assert not radar.capture_members(s)
    assert not radar.members(p, -2)[0]
    names, src = radar.members(p, -1)
    assert len(names) == 20 and src["size"]["n"] == 4
    p.close[:6, -1] = 18
    assert not radar.members(p, -1)[0]
    assert radar.daily(p, radar.features(p))["pool"] == 20


def test_rotation_freezes_denominator_and_tracks_carry(tmp_db):
    p = fixture(days=65)
    p.amount[0, -1] *= 20
    p.pct_change[:10, -1] = 1
    p.volume[:3, -1] *= 2
    for t in (-2, -1):
        assert radar.capture_members(snap(p, t))
    f = radar.features(p)
    rows = radar.daily(p, f)["rows"]
    current = radar.sectors(p, -1, rows)
    radar.previous_states(p, f, current)
    first = next(s for s in current if s["industry"] == "银行")
    assert first["ratio"] == pytest.approx((29 / 39) / 0.5)
    assert first["ex_top"] == pytest.approx((9 / 39) / 0.45)
    assert first["state"] == "头部集中" and first["risk"] and first["hot"] == 3
    assert first["trail"][0][0] == p.dates[-2] and first["trend"][60] == 0


def test_return_gaps_and_tradability():
    p = fixture()
    mask = np.zeros_like(p.close, dtype=bool)
    mask[0, 25] = True
    p.open[0, 26] = 11
    p.close[0, 28] = 9
    p.previous[0, 29] = 9
    p.close[0, 29] = 9.9
    result = replay.execution(p, mask, 1)
    assert result["deferred"] == 1 and result["delayed"] == 1 and result["n"] == 1
    assert result["net"] == pytest.approx(100 * (0.99 * 0.9985 / 1.0005 - 1))
    p.close[0, 27] = np.nan
    ret, _, _ = replay.outcomes(p, radar.features(p), 5)
    assert np.isnan(ret[0, 25])
    assert replay.execution(p, mask, 1)["n"] == 0


def test_news_uses_actual_visibility_and_revisions():
    p = fixture()
    code = p.symbols[0]
    days = p.dates
    revisions = [
        {"symbol": code, "key": "abc", "visible": days[4] + " 19:00:00", "risk": True},
        {"symbol": code, "key": "abc", "visible": days[6] + " 10:00:00", "risk": False},
    ]
    known, risk = replay.news_masks(p, revisions, [{"symbol": code, "checked_at": days[4] + " 19:05:00"}])
    assert not known[0, 4] and known[0, 5] and not known[0, 10]
    assert not risk[0, 4] and risk[0, 5] and not risk[0, 6]
    assert not known[1].any()


def test_lead_budget_and_missing_evidence(tmp_db):
    p = fixture()
    p.volume[:, 24] *= 2
    p.close[:5, 27] = 10.1
    p.volume[:5, 27] *= 3
    f = radar.features(p)
    result = replay.study(p, f)
    assert not result["sector_days"] and not result["coverage"]
    row = next(r for r in result["rows"] if r["label"] == "纯量价")
    assert row["n"] == 10 and row["lead"]["hits"] == 5 and row["lead"]["median"] == 3
    assert row["lead"]["miss"] == 0 and row["metrics"][5]["sector"] is None
    assert row["metrics"][20]["pending"] == 10 and row["metrics"][20]["avg"] is None


def test_history_and_dedup():
    quotes = [
        {
            "symbol": f"{i:06}",
            "name": "样本",
            "industry": "行业",
            "label": "放量",
            "stage": "watch",
            "risk": i == 3,
            "kind": "heavy_amount",
            "pct_change": 1,
            "heat": "近期新热",
        }
        for i in range(1, 7)
    ]
    rows = radar_routes._alerts({"events": quotes}, {"000004"}, "", "", False, "")
    assert len(rows) == 4 and rows[0]["symbol"] == "000004" and rows[1]["risk"]
    assert len(radar_routes._alerts({"events": quotes}, set(), "", "", False, "", "fresh")) == 6


def test_pages_cold_and_no_external_writes(tmp_db, monkeypatch):
    c = TestClient(app)
    for route in ("", "/rotation", "/replay", "/close"):
        response = c.get("/radar" + route)
        assert response.status_code == 200 and "等待同步" in response.text
        assert "/intel" in response.text and "no-store" in response.headers["cache-control"]
    assert c.get("/radar/close?page=-1").status_code == 422
    monkeypatch.setattr(tape, "tick", lambda: {"message": "非采集时段"})
    assert "非采集时段" in c.post("/radar/sample").text
    assert c.post("/radar/sample", headers={"origin": "https://external.example"}).status_code == 403


def test_pages_ready_and_output_escaped(tmp_db, monkeypatch):
    p = fixture()
    p.volume[0, -1] *= 2
    s = snap(p)
    s["rows"][0]["f14"] = "<script>alert(1)</script>"
    assert radar.capture_members(s)
    f = radar.features(p)
    monkeypatch.setattr(radar, "load", lambda key: (p, f))
    report = dict(radar._report(None), state="ready", message="已收盘")
    monkeypatch.setattr(radar, "latest", lambda: report)
    c = TestClient(app)
    result = c.get("/radar/close?rule=首日放量").text
    assert "000001" in result and "&lt;script&gt;" in result and "<script>alert(1)" not in result
    assert "银行" in c.get("/radar/rotation").text
    assert "近五日未热" not in c.get("/radar").text


def test_old_sector_labels_only_describe_intersection(tmp_db, monkeypatch):
    p = fixture()
    assert radar.capture_members(snap(p))
    prior = radar.daily(p, radar.features(p))["rows"]
    today = "2025-03-03"
    monkeypatch.setattr(history, "closed_days", lambda: list(p.dates))
    market = {
        s: {
            "name": "公司",
            "industry": "银行",
            "pct_change": 1,
            "daily_ratio": 2,
            "amount": 2e8,
            "asof": today + " 10:30:00",
        }
        for s in p.symbols
    }
    feed = {"state": "warming", "day": today, "industry_day": p.dates[-1], "market": market}
    assert not radar.intraday(p, feed)
    rows = radar.intraday(p, feed, prior_rows=prior)
    s = radar.sectors(p, -1, rows, live=True)[0]
    assert s["common"] == 10 and s["current_up"] == 10 and s["previous_up"] == 0
    assert s["state"] == "旧成分对照" and not s["risk"]
    assert not radar.intraday(p, dict(feed, state="stale"), prior_rows=prior)


def test_daily_summary_cache_unsigned_or_corrupted_not_used(tmp_db, monkeypatch):
    p = fixture()
    key = ("root", [(p.dates[-1], "sig")], 1)
    monkeypatch.setattr(radar, "load", lambda key: (p, radar.features(p)))
    monkeypatch.setattr(radar, "signature", lambda: key)
    report = radar._snapshot(key, persist=True)
    path = local.market_dir() / "radar-daily.json"
    assert path.is_file() and "watchlist" not in path.read_text()
    monkeypatch.setattr(radar, "_report", lambda key: {"day": "rebuilt"})
    assert radar._snapshot(key)["day"] == report["day"]
    assert radar._snapshot(("changed", *key[1:]))["day"] == "rebuilt"
    path.write_text("not json")
    assert radar._snapshot(key)["day"] == "rebuilt"


def test_observed_counts_distinct_episodes_and_confirmation_delay(tmp_db, monkeypatch):
    event = {"episode": "same", "first_seen": "2025-01-03 10:00:10", "observed_at": "2025-01-03 10:05:10"}
    monkeypatch.setattr(
        tape, "events", lambda limit: [dict(event, stage=s) for s in ("invalid", "confirmed", "watch")]
    )
    summary = radar_routes._observed(datetime.now(local.CN))
    assert summary["episodes"] == 1 and summary["confirmed"] == 1 and summary["invalid"] == 1
    assert summary["delay"] == 300 and summary["personal"]["delivered"] == 0


def test_intraday_rotation_distinguishes_batches_expiry_and_old_labels(tmp_db, monkeypatch):
    p = fixture()
    now = datetime(2025, 3, 3, 10, 35, 30, tzinfo=local.CN)
    day = "2025-03-03"
    stamp = day + " 10:35:30"
    monkeypatch.setattr(tape, "_now", lambda t=now: t)
    monkeypatch.setattr(history, "closed_days", lambda: list(p.dates))
    monkeypatch.setattr(history, "panel", lambda **kw: p)
    market = {
        s: {
            "name": "样本",
            "industry": "银行" if i < 10 else "材料",
            "industry_day": day,
            "amount": 2e8 if i < 3 else 1e8,
            "daily_ratio": 2 if i < 3 else 1,
            "pct_change": 1 if i < 10 else -1,
            "source": "东财",
            "quote_time": int(now.timestamp()),
            "asof": stamp,
        }
        for i, s in enumerate(p.symbols)
    }

    def event(i, minute):
        first = day + f" 10:{minute}:12"
        return {
            "symbol": p.symbols[i],
            "episode": str(i),
            "stage": "watch",
            "kind": "heavy_amount",
            "industry": "银行",
            "industry_day": day,
            "day": day,
            "source": "东财",
            "observed_at": first,
            "first_seen": first,
            "expires_at": day + " 10:36:00",
        }

    initial = [event(i, 30) for i in range(3)]
    active = [dict(e, stage="confirmed") for e in initial]
    monkeypatch.setattr(tape, "first_events", lambda episodes: initial, raising=False)
    feed = {
        "state": "warming",
        "day": day,
        "source": "东财",
        "industry_day": day,
        "asof": stamp,
        "market": market,
        "events": active,
        "requested": 20,
    }

    def bank():
        return next(s for s in radar.live_rotation(feed)["sectors"] if s["industry"] == "银行")

    assert bank()["state"] == "同批活跃" and bank()["batches"] == 1
    initial[2] = event(2, 34)
    active[2] = dict(initial[2], stage="confirmed")
    result = bank()
    assert result["state"] == "扩散" and result["elapsed"] == 240
    assert len(result["first_batch"]) == 2 and result["last_batch"][0]["symbol"] == p.symbols[2]
    for field, value in [
        ("industry_day", p.dates[-1]),
        ("source", "其他"),
        ("stage", "expired"),
        ("industry", "材料"),
    ]:
        initial[2] = dict(event(2, 34), **{field: value})
        assert not bank()["sequence"]
    initial[2] = event(2, 34)
    active[2]["expires_at"] = stamp
    assert not bank()["sequence"]
    assert not radar.live_rotation(dict(feed, state="stale"))["sectors"]
    assert not radar.live_rotation(dict(feed, asof=day + " 10:20:00"))["sectors"]
    assert not radar.live_rotation(dict(feed, industry_day=p.dates[-1]))["sectors"]


def test_tape_archived_stages_to_rotation(monkeypatch, tmp_db):
    p = fixture(days=25)
    day = "2025-02-05"
    monkeypatch.setattr(history, "closed_days", lambda: list(p.dates))
    monkeypatch.setattr(history, "panel", lambda *args, **kwargs: p)
    monkeypatch.setattr(tape.trading_days, "trade_dates", lambda: p.dates + (day,))
    for minute in (31, 32):
        now = datetime(2025, 2, 5, 10, minute, 10, tzinfo=local.CN)
        monkeypatch.setattr(tape, "_now", lambda t=now: t)
        rows = []
        for i, s in enumerate(p.symbols):
            multiple = 2 if i < (2 if minute == 31 else 3) else 1
            rows.append(
                {
                    "f12": s,
                    "f14": "证券" + s,
                    "f100": "银行" if i < 10 else "材料",
                    "f124": int(now.timestamp()),
                    "f2": 10.1 if i < 10 else 9.9,
                    "f3": 1 if i < 10 else -1,
                    "f15": 11,
                    "f16": 9,
                    "f18": 10,
                    "f5": multiple * 100000,
                    "f6": multiple * 1e8,
                }
            )
        snapshot = {"rows": rows, "date": day, "source": "本地", "requested": len(rows)}
        assert tape.tick(now=now, fetch=lambda value=snapshot: value)["state"] == "warming"
    feed = tape.latest()
    result = next(s for s in radar.live_rotation(feed)["sectors"] if s["industry"] == "银行")
    assert result["state"] == "扩散" and result["elapsed"] == 60
    assert [r["symbol"] for r in result["first_batch"]] == list(p.symbols[:2])
    assert result["last_batch"][0]["symbol"] == p.symbols[2]
    monkeypatch.setattr(
        radar,
        "latest",
        lambda: {"day": p.dates[-1], "state": "ready", "market": {}, "rows": [], "sectors": []},
    )
    page = TestClient(app).get("/radar/rotation?mode=live")
    assert "首批观测 10:31:10" in page.text and "最近跟随 10:32:10" in page.text
    assert "首尾相隔 60 秒" in page.text

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(radar, "latest", lambda: {"day": "", "state": "empty", "message": "等待同步"})
    held = {p.symbols[-1]: {"held": True, "name": "材料样本", "symbol": p.symbols[-1]}}
    monkeypatch.setattr(radar_routes, "datetime", Clock)
    monkeypatch.setattr(radar_routes.portfolio, "watchlist", lambda: held)
    preview = TestClient(app).get("/radar")
    assert "持仓行业盘中风险" in preview.text
    with radar_routes.get_db() as db:
        assert db.execute("SELECT COUNT(*) FROM intel_sector").fetchone()[0] == 0
    after = now.replace(hour=11, minute=50)
    monkeypatch.setattr(tape, "_now", lambda: after)
    assert not radar.live_rotation(feed)["sectors"]
    assert "最近跟随 10:32:10" not in TestClient(app).get("/radar/rotation?mode=live").text


def test_list_counts_shortcuts_and_history(tmp_db, monkeypatch):
    entries = [
        {
            "symbol": f"{i:06}",
            "name": "示例",
            "industry": "同业",
            "label": "累计高成交额",
            "stage": "watch",
            "kind": "heavy_amount",
            "pct_change": 1,
            "heat": "近期新热",
            "risk": False,
        }
        for i in range(1, 6)
    ]
    snap = dict(tape.latest(), events=entries)
    monkeypatch.setattr(tape, "latest", lambda: snap)
    monkeypatch.setattr(
        tape,
        "events",
        lambda limit: [
            dict(entries[0], stage="invalid", reason="条件未维持"),
            dict(entries[1], stage="expired", reason="采集失败"),
        ],
    )
    c = TestClient(app)
    page = c.get("/radar").text
    assert "5 条 · 5 只" in page and "筛选匹配 5 条 · 同行合并 3 条 · 展示 2 条" in page
    assert "近期新热 5" in page and "复查失效" in page
    assert "同行合并 0 条 · 展示 5 条" in c.get("/radar?all_rows=true").text
    assert "筛选匹配 1 条" in c.get("/radar?q=000001").text
    invalid = c.get("/radar?stage=invalid").text
    assert "条件未维持" in invalid and "采集失败" not in invalid
    assert "采集失败" in c.get("/radar?stage=expired").text


def test_archive_shanghai_and_replay_clipping(tmp_db, monkeypatch):
    assert radar_routes._local_stamp("2026-12-15T12:56:41.930495+08:00") == "2026-12-15 12:56:41"
    assert radar_routes._local_stamp("2026-12-15T04:56:41.930495Z") == "2026-12-15 12:56:41"
    assert radar_routes._local_stamp("bad") == ""
    record = {
        "episode": "A",
        "symbol": "000001",
        "stage": "confirmed",
        "observed_at": "2026-01-01 10:00:22",
        "asof": "2026-01-01 10:00:11",
    }
    archive = [
        record,
        dict(record, stage="invalid"),
        dict(record, stage="expired", episode="B", reason="采集失败"),
        dict(record, stage="expired", episode="C", reason="时段结束"),
        dict(record, stage="expired", episode="D", reason="跨日、时段结束、切源或连续采样中断"),
    ]
    archive.extend(dict(record, stage="watch", episode="E", symbol="000002") for _ in range(995))
    archive.append(dict(record, stage="watch", symbol="000003"))
    monkeypatch.setattr(tape, "events", lambda limit: archive[:limit])
    result = radar_routes._observed(datetime.now(local.CN))
    assert result["truncated"] and result["symbols"] == 2 and result["without_watch"] == 4
    assert result["source_delay"] == 11 and result["source_n"] == 1 and result["invalid"] == 1
    assert result["technical"] == result["session_end"] == result["unknown"] == 1
    text = TestClient(app).get("/radar/replay").text
    assert "较早阶段已截断" in text and "11 秒" in text and "未测量用户实际收件延迟" in text
