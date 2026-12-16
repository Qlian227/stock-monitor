"""量能网页离线验收。用独立生成的价格矩阵、账户库和行情记录运行真实模板。"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_monitor import cache, db, intel, radar, tape, volume_evidence
from stock_monitor.config import get_settings
from stock_monitor.datasource import history, local
from stock_monitor.main import app
from stock_monitor.web import live

URL = "/radar/volume"
CODE = "600505"


@pytest.fixture
def market(tmp_db, monkeypatch):
    days = tuple(pd.bdate_range("2025-01-01", periods=70).strftime("%Y-%m-%d"))
    symbols = (CODE,) + tuple(f"{i:06}" for i in range(1, 32))

    def arr(x):
        return np.full((len(symbols), len(days)), float(x))

    p = history.Panel(
        days, symbols, arr(10), arr(11), arr(9), arr(10), arr(100000), arr(100_000_000), arr(10), arr(0)
    )
    p.volume[0, -3:] = [200000, 1200000, 700000]
    p.close[0, -1], p.pct_change[0, -1] = 9, -10
    p.amount[0, :-3] = 32_000_000
    p.volume[1, -1] *= 2
    p.amount[1, :] = 24_000_000
    p.high[2, -1] = 9
    p.volume[3, -1] *= 3
    entries = {
        i: ("样本电力" if i == 0 else "样本" + code, "电力" if i < 15 else "钢铁")
        for i, code in enumerate(symbols)
    }
    monkeypatch.setattr(history, "panel_signature", lambda: tuple((d, 1) for d in days))
    monkeypatch.setattr(history, "panel", lambda: p)
    monkeypatch.setattr(
        radar,
        "members",
        lambda panel, t: (
            (entries, {"source": "样本", "date": panel.dates[t]}) if panel.dates[t] == days[-1] else ({}, {})
        ),
    )
    monkeypatch.setattr(live, "read", lambda key, fn: (cache.peek(key) or fn(), "ready"))
    return TestClient(app), days


def test_cold_and_input(tmp_db, monkeypatch):
    c = TestClient(app)
    assert "等待收盘同步" in c.get(URL).text
    for query in ("day=xxx", "page=0", "page=10001", "h=4", "mode=other", "risk=predicted", "q=" + "z" * 51):
        assert c.get(URL + "?" + query).status_code == 422
    assert c.post(URL).status_code == 405
    monkeypatch.setattr(radar, "signature", lambda: ("", tuple([("2025-01-01", 1)] * 22)))
    monkeypatch.setattr(live, "read", lambda *a: (None, "loading"))
    assert "data-pending" in c.get(URL).text
    monkeypatch.setattr(live, "read", lambda *a: (None, "failed"))
    assert "本地计算失败" in c.get(URL).text


def test_daily_search_and_quality(market):
    c, days = market
    r = c.get("/radar/close?q=" + CODE)
    assert r.history[0].status_code == 303 and r.url.path == URL
    assert "private, no-store" == r.headers["cache-control"]
    assert all(
        k in r.text
        for k in (
            "样本电力",
            "7.0000×",
            "-10.00%",
            "放量大跌",
            "原放量突破未命中",
            "今天不属于首日放量",
            "量能时间线",
            "资金流向未知",
        )
    )
    assert "7.0000×" in c.get(URL, params={"q": "样本电力"}).text
    assert "独立量能 · 样本电力" in c.get("/radar/close", params={"q": "样本电力"}).text
    named = c.get("/radar/close", params={"q": "样本000003", "all_rows": "true"}).text
    assert named.count("独立量能 · 样本000003") == 1
    table = named.split("<table>", 1)[1].split("</table>", 1)[0]
    assert "样本000003" in table and "独立量能" not in table
    assert "7.0000×" in c.get(URL, params={"q": CODE, "risk": "normal"}).text
    old = c.get(URL, params={"q": CODE, "day": days[-3]}).text
    assert "2.0000×" in old and "3200.00 万" in old and "原雷达排除本股" in old
    assert "样本电力" not in old and "7.0000×" not in old
    assert "样本不足" in c.get(URL, params={"q": CODE, "day": days[1]}).text
    assert "一字行情" in c.get(URL + "?q=000002").text
    assert "未找到" in c.get(URL + "?q=699999").text
    assert "未进入主池" in c.get(URL + "?q=000001").text
    assert "不在可用窗口" in c.get(URL + "?day=2025-02-31").text
    assert "<script>boom" not in c.get(URL, params={"q": "<script>boom</script>"}).text


def test_filters_pagination_and_tracking(market):
    c, days = market
    landing = c.get(URL + "?unknown_token=should_not_travel").text
    assert "下一页" in landing and "should_not_travel" not in landing
    assert "上一页" in c.get(URL + "?page=2").text
    assert "样本000001" not in landing
    assert "样本000001" in c.get(URL, params={"pool": "low", "rule": "首日放量"}).text
    hit = c.get(URL, params={"industry": "电力", "risk": "risk", "sort": "weak", "rule": "5倍量"})
    assert "样本电力" in hit.text and "样本000003" not in hit.text
    assert "样本电力" not in c.get(URL + "?watching=true").text
    with db.get_db() as conn:
        conn.execute("INSERT INTO watchlist(symbol,added_at) VALUES(?,?)", (CODE, days[-1]))
    assert "样本电力" in c.get(URL + "?watching=true").text
    track = c.get(URL + "?mode=tracking&q=" + CODE).text
    assert "负反馈" in track and "后续触发" in track and "第 2 日" in track
    for h in (1, 5, 10, 20):
        check = c.get(URL, params={"mode": "replay", "h": h}).text
        assert f"历史验证 · T + {h} 日" in check and "最不利幅度" in check
    assert "电力 →" in c.get(URL + "?mode=sectors").text
    assert "历史成分缺失" in c.get(URL + "?mode=sectors&day=" + days[-2]).text


def test_live_and_historical_separation(market, monkeypatch):
    c, days = market
    base = {
        "symbol": CODE,
        "day": days[-1],
        "name": "盘中样本",
        "labels": ["累计2倍量"],
        "low_liquidity": True,
        "source": "测试",
        "sector": "电力",
        "amount": 0.8,
        "tier": "当日达线",
        "first_seen": days[-1] + " 10:01:00",
        "asof": days[-1] + " 10:01:00",
        "risk": True,
        "volume": 200000,
        "pct": 1,
        "close": 10.1,
        "vr": 2,
        "ar": 1,
        "yday": 2,
    }
    monkeypatch.setattr(tape, "latest", lambda: {"day": days[-1], "state": "ready", "market": {}})
    monkeypatch.setattr(tape, "volume_live", lambda feed: {"rows": [base], "pool": 1, "state": "ready"})
    monkeypatch.setattr(
        tape,
        "volume_history",
        lambda day, symbol, limit: [dict(base, name="旧样本", day=day, label="累计2倍量")],
    )
    fresh = c.get(URL + "?mode=live&pool=low").text
    assert "盘中样本" in fresh and "旧样本" not in fresh
    assert "盘中样本" not in c.get(URL + "?mode=live&pool=main").text
    past = c.get(URL + "?mode=live&day=" + days[-2]).text
    assert "旧样本" in past and "盘中样本" not in past
    monkeypatch.setattr(tape, "volume_live", lambda feed: {"state": "stale", "rows": [base]})
    assert "旧样本" in c.get(URL + "?mode=live").text


def _record(day, time, net, source="东财资金流", symbol=CODE, kind="live", evidence_day=None):
    details = {
        "symbol": symbol,
        "evidence_day": evidence_day or day,
        "fund_flow": [{"date": day, "source": source, "main_net": net}],
    }
    with db.get_db() as conn:
        conn.execute(
            """INSERT INTO analyses(symbol,decision,strategy_version,snapshot,source,created_at)
                     VALUES(?, 'hold', 'v1', ?, ?, ?)""",
            (CODE, db.dumps({"stock": details}), kind, day + " " + time),
        )


def test_personal_evidence_cutoff_and_account_boundary(market, monkeypatch, tmp_path):
    c, days = market
    day = days[-1]
    doc = {
        "key": "d",
        "day": day,
        "kind": "交易",
        "title": "账户甲核验",
        "published": day + " 09:00:00",
        "url": "https://static.cninfo.com.cn/docs/one.pdf",
    }
    facts = {"day": day, "lines": ["私有财报样本"], "warnings": []}
    intel.record(CODE, [doc], "样本", day + " 10:00:00", facts)
    intel.record(
        CODE, [dict(doc, title="收盘后修订")], "样本", day + " 15:00:01", dict(facts, lines=["收盘后数据"])
    )
    _record(day, "14:58:10", 1e6)
    _record(day, "14:58:11", 2e6, symbol="000001")
    _record(day, "14:58:12", 3e6, source="")
    _record(day, "14:58:13", 4e6, kind="backfill")
    _record(day, "14:58:14", 5e6, evidence_day=days[-2])
    _record(day, "15:00:01", 6e6)
    html = c.get(URL + "?q=" + CODE).text
    assert "账户甲核验" in html and "私有财报样本" in html and "+100.00 万元" in html
    assert "收盘后修订" not in html and "收盘后数据" not in html
    assert "账户甲核验" not in c.get(URL + "?q=" + CODE + "&day=" + days[-2]).text
    monkeypatch.setenv("DB_PATH", str(tmp_path / "second.sqlite3"))
    get_settings.cache_clear()
    db.init_db()
    second = c.get(URL + "?q=" + CODE).text
    assert "7.0000×" in second and "账户甲核验" not in second and "资金流向未知" in second
    for url in [
        "javascript:alert(1)",
        "https://data.eastmoney.com@elsewhere.invalid/",
        "https://bad.invalid/",
    ]:
        assert not volume_evidence._link(url)


def test_public_flow_requires_source_market_and_observation_time(tmp_db):
    day = "2025-03-20"

    def stamp(time):
        return datetime.fromisoformat(day + " " + time).replace(tzinfo=local.CN).timestamp()

    path = local.close_path("market")
    row = {"f12": CODE, "f13": 1, "f62": -1e6, "f124": stamp("14:59:01"), "source": "东财"}

    def write(item, recorded="14:59:21"):
        local.write_json(
            path,
            {
                "rows": [item],
                "date": day,
                "batch_started": stamp("14:59:00"),
                "fetched": "03-20 14:59:20",
                "source": "东财",
            },
        )
        os.utime(path, (stamp(recorded), stamp(recorded)))
        return volume_evidence.for_symbol(CODE, day)["flow"]

    assert write(row)["net"] == -1e6
    assert write(row, "17:00:00") is None
    assert write(dict(row, source="其他")) is None
    assert write(dict(row, f13=0)) is None
    assert write(dict(row, f124=stamp("15:00:01"))) is None
