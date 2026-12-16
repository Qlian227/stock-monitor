"""离线成交量、历史穿越和跟踪期回归。合成日线不依赖当前市场。"""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from stock_monitor import radar, volume
from stock_monitor.datasource import history, local
from stock_monitor.review import volume as replay


def panel(days=121, n=18):
    def matrix(x):
        return np.full((n, days), float(x))

    dates = tuple(pd.bdate_range("2025-01-01", periods=days).strftime("%Y-%m-%d"))
    return history.Panel(
        dates,
        tuple(f"{s + 1:06}" for s in range(n)),
        matrix(10),
        matrix(10.5),
        matrix(9.5),
        matrix(10),
        matrix(100000),
        matrix(100_000_000),
        matrix(10),
        matrix(0),
    )


def window(p, begin=0, end=None):
    return replace(
        p,
        dates=p.dates[begin:end],
        **{k: a[:, begin:end] for k, a in vars(p).items() if isinstance(a, np.ndarray)},
    )


def data(p):
    f = radar.features(p)
    return p, f, volume.features(p, f)


def test_liquidity_expansion_is_independent(tmp_db):
    p = panel()
    p.volume[:3, -1] *= 2
    p.amount[1:3] = 30e6
    p.amount[1, -1] = 50e6
    p, f, v = data(p)
    d = volume.daily(p, f, v)
    assert f["masks"]["首日放量"][:, -1].sum() == 1
    assert d["counts"]["首日放量"] == 2
    assert d["low_counts"]["首日放量"] == 1
    assert d["low_rows"][0]["symbol"] == p.symbols[2]
    diag = volume.detail(p, f, v, p.symbols[2])
    assert diag["row"]["vr"] == 2 and not diag["eligible"] and "低流动性" in diag["reasons"][0]
    assert "首日放量" in diag["row"]["labels"]
    assert d["pool"] == len(p.symbols) - 1
    assert all(r["symbol"] != p.symbols[2] for r in volume.tracking(p, f, v))
    assert replay.study(p, f, v)["rows"][0]["n"] == 2


def test_multiday_spike_reacceleration_and_fall(tmp_db):
    p = panel()
    p.volume[0, -4:] = [2e5, 6e5, 13e5, 7e5]
    p.pct_change[0, -1] = -10
    p.close[0, -1] = 9
    p.low[0, -1] = 9
    p.volume[1, -2:] = [4e4, 9e4]
    p.volume[2, -2:] = [4e5, 1.8e5]
    p, f, v = data(p)
    m = v["masks"]
    assert m["首日放量"][0, -4] and not m["首日放量"][0, -3:].any()
    assert m["较昨日翻倍"][0, -3:-1].all() and m["连续加速"][0, -2]
    assert not m["持续高量"][0, -3] and m["持续高量"][0, -2]
    assert m["5倍量"][0, -1] and m["10倍量"][0, -2]
    assert m["放量大跌"][0, -1] and m["放量破位"][0, -1] and v["risk"][0, -1]
    assert m["较昨日翻倍"][1, -1] and not m["2倍量"][1, -1]
    assert m["较昨日减半"][2, -1] and not m["0.5倍量"][2, -1]
    row = volume.detail(p, f, v, p.symbols[0])["row"]
    assert row["streak"] == 4 and row["vr"] == 7 and row["amount"] == 1
    track = next(r for r in volume.tracking(p, f, v) if r["symbol"] == p.symbols[0])
    assert track["age"] == 3 and track["negative"] and track["change"] == pytest.approx(-10)


def test_shrink_variants_and_recovery():
    p = panel()
    p.volume[0, -6:] = [1e5, 9e4, 8e4, 7e4, 6e4, 5.5e4]
    p.volume[1, -5:] = 3e4
    p.pct_change[1, -1] = 1
    p.volume[2, -3:] = [3e4, 4e4, 1.5e5]
    p.volume[3, -2:] = [3e5, 8e4]
    p.volume[4, -1] = 5e4
    p.pct_change[4, -1] = -1
    m = data(p)[2]["masks"]
    assert m["连续5日缩量"][0, -1] and not m["连续5日极缩"][0, -1]
    assert m["连续5日极缩"][1, -1] and not m["连续3日缩量"][1, -1]
    assert m["0.3倍量"][1, -1] and m["上涨缩量"][1, -1]
    assert m["缩后再放"][2, -1] and not m["首日放量"][2, -1]
    assert m["放后缩量企稳"][3, -1]
    assert m["首日缩量"][4, -1] and m["较昨日减半"][4, -1] and m["下跌缩量"][4, -1]


def test_extremes_require_complete_baselines_and_low_position():
    p = panel()
    p.volume[0, -1] = 5e5
    p.volume[1, -4:] = [1.2e5, 1.3e5, 1.4e5, 1.5e5]
    p.volume[2, -1] = 2e4
    p.volume[3, -1] = 6e5
    p.volume[3, -15] = 5e5
    p.volume[4, -1] = 6e5
    p.volume[5, -1] = 5e5
    p.volume[5, -94] = np.nan
    for i in (0, 1, 3):
        p.close[i, -41:-1] = np.linspace(10, 8, 40)
        p.previous[i, -40:] = p.close[i, -41:-1]
        p.close[i, -1] = 8
    _, _, v = data(p)
    m = v["masks"]
    assert m["低位首次巨量"][0, -1]
    assert m["低位温和放量"][1, -1] and v["trend3_10"][1, -1] == pytest.approx(1.3)
    assert not m["低位首次巨量"][3, -1] and not m["低位首次巨量"][4, -1]
    assert m["120日天量"][0, -1] and not m["120日天量"][:, :-1].any()
    assert m["120日地量"][2, -1]
    assert m["60日天量"][5, -1] and not m["120日天量"][5, -1]


def test_diagnostic_filters_and_individual_metrics(tmp_db):
    p = panel()
    p.high[0, -1] = p.low[0, -1] = 10
    p.previous[1, -3] = 8
    p.amount[2, -3] = np.nan
    p.volume[3, -1] = np.nan
    p.volume[4, -1] = 3e5
    p.volume[5, -1] = 1e5
    p, f, v = data(p)
    for i, why in enumerate(["一字", "衔接", "不完整", "成交量缺失"]):
        result = volume.detail(p, f, v, p.symbols[i])
        assert not result["eligible"] and any(why in text for text in result["reasons"])
        assert not result["row"]["labels"]
    item = volume.detail(p, f, v, p.symbols[4])
    assert [x["ratio"] for x in item["metrics"]] == [3] * 7
    assert item["metrics"][-1]["percentile"] == 100
    short = volume.detail(p, f, v, p.symbols[5], 10)
    assert not short["eligible"] and short["metrics"][-1]["base"] is None
    assert "样本不足" in short["reasons"][0]
    assert volume.detail(p, f, v, p.symbols[5])["eligible"]
    assert "未命中" in volume.detail(p, f, v, p.symbols[5])["reasons"][0]
    assert volume.detail(p, f, v, "999999")["row"] is None


def test_members_and_st_filter_do_not_leak_backwards(tmp_db):
    p = panel()
    p.volume[:3, -1] = 3e5
    day = p.dates[-1]
    stamp = int(datetime.fromisoformat(day + " 15:01:00").replace(tzinfo=local.CN).timestamp())
    rows = [{"f12": s, "f14": "样本", "f100": "行业", "f2": 10, "f124": stamp} for s in p.symbols]
    rows[0]["f14"] = "*ST样本"
    rows[1]["f2"] = 9
    snap = {"date": day, "requested": len(rows), "rows": rows}
    local.write_json(local.close_path("market"), snap)
    assert radar.capture_members(snap)
    p, f, v = data(p)
    d = volume.daily(p, f, v)
    assert d["pool"] == 16
    diag = volume.detail(p, f, v, p.symbols[0])
    assert not diag["eligible"] and not diag["row"]["labels"] and "ST" in diag["reasons"][0]
    assert not volume.detail(p, f, v, p.symbols[1])["row"]["labels"]
    item = volume.detail(p, f, v, p.symbols[2])
    assert item["row"]["vs_sector"] == 3 and item["row"]["vs_market"] == 3
    assert item["history"][1]["sector"] == "" and item["history"][1]["vs_sector"] is None


def test_twenty_day_anchor_expiry_discontinuity_and_shifting_start(tmp_db):
    p = panel()
    p.volume[0, [21, 42, 63, 84, 100, 110]] = 3e5
    p.volume[1, 99] = 3e5
    p.volume[2, 106] = 3e5
    p.volume[2, 114] = np.nan
    p, f, v = data(p)
    items = {r["symbol"]: r for r in volume.tracking(p, f, v)}
    assert p.symbols[1] not in items
    a = items[p.symbols[0]]
    assert a["start"] == p.dates[100] and a["age"] == 20 and a["r20"] == 0
    assert p.dates[110] in a["later"]
    b = items[p.symbols[2]]
    assert b["evolution"] == "路径中断" and b["change"] is None and b["r10"] is None and b["r5"] == 0
    shifted = volume.tracking(*data(window(p, 1)))
    assert [(r["symbol"], r["start"]) for r in items.values()] == [(r["symbol"], r["start"]) for r in shifted]


def test_forward_cutoff_all_masks_and_rolling_study(tmp_db):
    rng = np.random.default_rng(401)
    p = panel()
    p.volume[:] = rng.integers(15000, 350000, size=p.volume.shape)
    p.close[:] = 10 * np.cumprod(1 + rng.normal(0, 0.01, p.volume.shape), axis=1)
    p.previous[:, 1:] = p.close[:, :-1]
    p.high[:] = p.close * 1.02
    p.low[:] = p.close * 0.98
    p.pct_change[:] = 100 * (p.close / p.previous - 1)
    p, f, v = data(p)
    for n in (22, 39, 65, 93, 119):
        q, g, w = data(window(p, end=n))
        for k, mask in v["masks"].items():
            np.testing.assert_array_equal(mask[:, :n], w["masks"][k])
        for k in ("major", "risk", "pool", "low_bits"):
            np.testing.assert_array_equal(v[k][:, :n], w[k])
        assert replay.study(p, f, v, n - 1) == replay.study(q, g, w)
        assert volume.tracking(p, f, v, n - 1) == volume.tracking(q, g, w)
        assert volume.detail(p, f, v, p.symbols[0], n - 1) == volume.detail(q, g, w, p.symbols[0])


def test_future_does_not_define_entry_or_completed_path(tmp_db):
    p = panel(days=37)
    p.volume[0, 30] = 3e5
    p.volume[1, 30] = 3e5
    p.close[0, 31] = 10.5
    p.previous[0, 32] = 10.5
    p.low[0, 31] = 9
    p.volume[1, 34] = np.nan
    p, f, v = data(p)
    record = replay.study(p, f, v)["rows"][0]
    assert record["n"] == 2
    stats = record["metrics"]
    assert stats["1"]["avg"] == pytest.approx(2.5) and stats["1"]["win"] == 50
    assert stats["5"]["n"] == 1 and stats["5"]["missing"] == 1 and stats["5"]["adverse"] == pytest.approx(-10)
    assert stats["20"]["pending"] == 2 and stats["20"]["avg"] is None
    assert sum(r["n"] for r in record["regimes"]) == 1
    assert replay.study(p, f, v, 30)["rows"][0]["metrics"]["1"]["pending"] == 2


def test_st_when_industry_incomplete_is_never_an_entry(tmp_db):
    p = panel()
    p.volume[:2, -2] = 4e5
    day = p.dates[-2]
    stamp = int(datetime.fromisoformat(day + " 15:01:00").replace(tzinfo=local.CN).timestamp())
    rows = [{"f14": "退市缺失"}, {"f12": p.symbols[0], "f14": "*ST样本", "f124": stamp}]
    local.write_json(local.close_path("market"), {"date": day, "requested": 18, "rows": rows})
    p, f, v = data(p)
    d = volume.daily(p, f, v, -2)
    assert not d["source"] and d["counts"]["首日放量"] == 1
    assert volume.detail(p, f, v, p.symbols[0], -2)["row"]["labels"] == []
    assert [r["symbol"] for r in volume.tracking(p, f, v)] == [p.symbols[1]]
    assert replay.study(p, f, v)["rows"][0]["n"] == 1


def test_public_cache_reuse_and_read_only_requests(tmp_db, monkeypatch):
    p, f, v = data(panel())
    key = (str(local.market_dir()), tuple((d, (n,)) for n, d in enumerate(p.dates)), (), None)
    monkeypatch.setattr(radar, "signature", lambda: key)
    monkeypatch.setattr(volume, "load", lambda key: (p, f, v))
    dest = local.market_dir() / "volume-daily.json"
    assert volume.snapshot()["pool"] == len(p.symbols)
    assert not dest.exists()
    volume.refresh_daily()
    assert dest.exists()
    volume._summary.cache_clear()
    monkeypatch.setattr(volume, "load", lambda key: pytest.fail("共享快照命中时不应重新计算"))
    assert volume.snapshot()["pool"] == len(p.symbols)
    assert volume.snapshot("1990-01-01")["state"] == "error"
    assert not volume.diagnose(p.symbols[0], "1990-01-01")["eligible"]
    monkeypatch.setattr(radar, "signature", lambda: ("", (), (), None))
    assert volume.snapshot()["state"] == "empty"
