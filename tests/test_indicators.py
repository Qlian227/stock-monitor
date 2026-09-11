"""指标计算表驱动测试：全部用合成数据，不依赖网络。"""
import numpy as np
import pandas as pd
import pytest

from stock_monitor.indicators import (
    atr,
    cross_events,
    indicators_snapshot,
    macd,
    moving_average,
    overhead_pct,
    rsi,
    vol_percentile,
    volume_ratio,
    vwap,
)


def make_df(closes, volumes=None):
    n = len(closes)
    if volumes is None:
        volumes = [1_000_000] * n
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
            "open": closes,
            "close": closes,
            "high": closes,
            "low": closes,
            "volume": volumes,
            "amount": closes,
        }
    )


class TestMovingAverage:
    @pytest.mark.parametrize(
        "closes, n, expected_last",
        [
            ([1, 2, 3, 4, 5], 5, 3.0),
            ([10, 10, 10, 10], 3, 10.0),
            ([1, 2, 3], 5, None),  # 数据不足为 NaN
        ],
    )
    def test_last_value(self, closes, n, expected_last):
        ma = moving_average(pd.Series(closes, dtype=float), n)
        if expected_last is None:
            assert pd.isna(ma.iloc[-1])
        else:
            assert ma.iloc[-1] == pytest.approx(expected_last)


class TestMacd:
    def test_uptrend_diff_positive(self):
        closes = pd.Series(np.linspace(10, 30, 60))
        dif, dea, hist = macd(closes)
        assert dif.iloc[-1] > 0
        assert dea.iloc[-1] > 0

    def test_downtrend_diff_negative(self):
        closes = pd.Series(np.linspace(30, 10, 60))
        dif, dea, _ = macd(closes)
        assert dif.iloc[-1] < 0

    def test_golden_cross_detected(self):
        # 先跌后涨，制造一次 DIF 上穿 DEA
        closes = [30 - i * 0.5 for i in range(40)] + [10 + i * 0.8 for i in range(40)]
        dif, dea, _ = macd(pd.Series(closes))
        events = cross_events(dif, dea)
        assert (events == "golden").any()

    def test_dead_cross_detected(self):
        closes = [10 + i * 0.5 for i in range(40)] + [30 - i * 0.8 for i in range(40)]
        dif, dea, _ = macd(pd.Series(closes))
        events = cross_events(dif, dea)
        assert (events == "dead").any()


class TestRsi:
    @pytest.mark.parametrize(
        "closes, expected",
        [
            ([10 + i for i in range(40)], 100.0),  # 全上涨
            ([40 - i for i in range(40)], 0.0),  # 全下跌
            ([10] * 40, 50.0),  # 零波动 → 中性
        ],
    )
    def test_extremes(self, closes, expected):
        result = rsi(pd.Series(closes, dtype=float))
        assert result.iloc[-1] == pytest.approx(expected)

    def test_range(self):
        rng = np.random.default_rng(42)
        closes = pd.Series(100 + rng.normal(0, 1, 100).cumsum())
        result = rsi(closes)
        assert result.iloc[-2:].between(0, 100).all()


class TestVolumeRatio:
    def test_double_volume(self):
        volumes = [100] * 6 + [200]
        vr = volume_ratio(pd.Series(volumes, dtype=float))
        assert vr.iloc[-1] == pytest.approx(2.0)

    def test_insufficient_data_is_nan(self):
        vr = volume_ratio(pd.Series([100.0, 100.0]))
        assert pd.isna(vr.iloc[-1])


class TestIndicatorsSnapshot:
    def test_bullish_alignment_on_steady_uptrend(self):
        closes = [10 + i * 0.1 for i in range(80)]
        snap = indicators_snapshot(make_df(closes))
        assert snap["ma_bullish"] is True
        assert snap["macd_dif"] > snap["macd_dea"]
        assert 0 <= snap["rsi14"] <= 100

    def test_returns_none_when_insufficient(self):
        assert indicators_snapshot(make_df([10.0] * 10)) is None
        assert indicators_snapshot(None) is None

    def test_pct_change_1d(self):
        closes = [10.0] * 79 + [11.0]
        snap = indicators_snapshot(make_df(closes))
        assert snap["pct_change_1d"] == pytest.approx(10.0)


class TestAtr:
    def test_constant_price_zero_atr(self):
        df = make_df([10.0] * 40)
        assert atr(df["close"], df["high"], df["low"]).iloc[-1] == pytest.approx(0.0)

    def test_fixed_range_converges(self):
        # 每日高-低固定 1.0 → TR=1，Wilder 平滑收敛到 1
        closes = [10.0 + (i % 2) * 0.1 for i in range(60)]
        df = make_df(closes)
        df["high"], df["low"] = df["close"] + 0.5, df["close"] - 0.5
        assert atr(df["close"], df["high"], df["low"]).iloc[-1] == pytest.approx(1.0, abs=0.05)

    def test_snapshot_contains_new_stats(self):
        closes = [10 + i * 0.1 for i in range(80)]
        snap = indicators_snapshot(make_df(closes))
        assert snap["atr14"] is not None and snap["atr14"] >= 0
        assert snap["atr_pct"] is not None
        assert snap["chip_dev"] is not None
        assert 0 <= snap["overhead_pct"] <= 100
        assert 0 <= snap["vol_percentile"] <= 100


class TestVwapAndOverhead:
    def test_vwap_volume_weighted(self):
        # 两日：收盘 10 量 1 / 收盘 20 量 3 → vwap = (10+60)/4 = 17.5
        df = make_df([10.0, 20.0], volumes=[1.0, 3.0])
        assert vwap(df) == pytest.approx(17.5)

    def test_vwap_zero_volume_none(self):
        df = make_df([10.0] * 3, volumes=[0.0, 0.0, 0.0])
        assert vwap(df) is None

    def test_overhead_half(self):
        # 4 日：现价 10（最后一日收盘=现价不计入），11/11 两日在上方 → 2/4 = 50%
        df = make_df([11.0, 11.0, 9.0, 10.0])
        assert overhead_pct(df) == pytest.approx(50.0)

    def test_vol_percentile_max(self):
        vols = [100.0] * 9 + [500.0]
        df = make_df([10.0] * 10, volumes=vols)
        assert vol_percentile(df) == pytest.approx(100.0)

    def test_vol_percentile_min(self):
        vols = [500.0] * 9 + [100.0]
        df = make_df([10.0] * 10, volumes=vols)
        assert vol_percentile(df) == pytest.approx(10.0)
