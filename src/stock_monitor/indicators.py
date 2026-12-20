"""技术指标计算：纯 pandas 实现，输入均为按日期升序排列的行情 DataFrame。

约定 DataFrame 列：date, open, close, high, low, volume, amount（升序）。
"""
import math

import numpy as np
import pandas as pd


def moving_average(close: pd.Series, n: int) -> pd.Series:
    return close.rolling(n).mean()


def ema(close: pd.Series, n: int) -> pd.Series:
    return close.ewm(span=n, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """返回 (DIF, DEA, MACD柱)。A股惯例柱值 = 2*(DIF-DEA)。"""
    dif = ema(close, fast) - ema(close, slow)
    dea = ema(dif, signal)
    hist = (dif - dea) * 2
    return dif, dea, hist


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder 平滑 RSI。全上涨收敛到 100，全下跌收敛到 0，零波动取中性 50。"""
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    out = 100 - 100 / (1 + gain / loss)  # loss=0 且 gain>0 时自然得 100
    return out.fillna(50.0)


def volume_ratio(volume: pd.Series, n: int = 5) -> pd.Series:
    """量比：当日成交量 / 前 n 日均量。"""
    return volume / volume.rolling(n).mean().shift(1)


def cross_events(dif: pd.Series, dea: pd.Series) -> pd.Series:
    """金叉/死叉标记序列：'golden'（DIF 上穿 DEA）、'dead'（下穿）、其余 None。"""
    prev_above = (dif > dea).shift(1, fill_value=False)
    now_above = dif > dea
    events = pd.Series(None, index=dif.index, dtype=object)
    events[now_above & ~prev_above] = "golden"
    events[~now_above & prev_above] = "dead"
    return events


def atr(close: pd.Series, high: pd.Series, low: pd.Series, n: int = 14) -> pd.Series:
    """n 日平均真实波幅（Wilder 平滑）。TR = max(高-低, |高-昨收|, |低-昨收|)。"""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def vwap(df: pd.DataFrame, window: int = 120) -> float | None:
    """近 window 日成交量加权平均价（近似市场平均持仓成本）。"""
    tail = df.tail(window)
    vol = tail["volume"]
    total = float(vol.sum())
    if total <= 0:
        return None
    return float((tail["close"] * vol).sum() / total)


def overhead_pct(df: pd.DataFrame, price: float | None = None, window: int = 120) -> float | None:
    """上方套牢量占比（%）：过去 window 日内收盘价高于现价的交易日成交量占总成交量比。"""
    tail = df.tail(window)
    p = price if price is not None else float(df["close"].iloc[-1])
    total = float(tail["volume"].sum())
    if total <= 0:
        return None
    return float(tail["volume"][tail["close"] > p].sum() / total * 100)


def vol_percentile(df: pd.DataFrame, window: int = 250) -> float | None:
    """最新成交量在过去 window 日中的分位（0~100，量能历史参照）。"""
    tail = df["volume"].tail(window)
    if len(tail) < 2:
        return None
    last = tail.iloc[-1]
    return float((tail <= last).mean() * 100)


def indicators_snapshot(df: pd.DataFrame) -> dict | None:
    """取最新一根 K 线的指标摘要，供展示与 LLM 分析使用。数据不足返回 None。"""
    if df is None or len(df) < 26:
        return None
    close, volume = df["close"], df["volume"]
    values = df[["close", "high", "low", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :3] <= 0).any() or (values[:, 3] < 0).any():
        return None
    ma5, ma10, ma20, ma60 = (moving_average(close, n) for n in (5, 10, 20, 60))
    dif, dea, hist = macd(close)
    r = rsi(close)
    vr = volume_ratio(volume)
    a = atr(close, df["high"], df["low"])
    last = -1
    ma_list = [ma5, ma10, ma20, ma60]
    price = float(close.iloc[last])
    bullish = all(
        ma_list[i].iloc[last] > ma_list[i + 1].iloc[last] for i in range(3)
    ) and not any(pd.isna(m.iloc[last]) for m in ma_list)
    cross = cross_events(dif, dea).iloc[last]
    if cross is not None and pd.isna(cross):
        cross = None
    vwap_v = vwap(df)
    a_v = float(a.iloc[last])

    def _round(v, digits=2):
        return None if v is None or not math.isfinite(v) else round(float(v), digits)

    return {
        "date": str(df["date"].iloc[last]),
        "price": round(price, 4),
        "bars": len(df),
        "pct_change_1d": round((price / float(close.iloc[-2]) - 1) * 100, 2),
        "pct_change_5d": round((price / float(close.iloc[-6]) - 1) * 100, 2),
        "pct_change_20d": round((price / float(close.iloc[-21]) - 1) * 100, 2),
        "up_days_10": int((close.diff().tail(10) > 0).sum()),
        "ma5": round(float(ma5.iloc[last]), 2),
        "ma10": round(float(ma10.iloc[last]), 2),
        "ma20": round(float(ma20.iloc[last]), 2),
        "ma60": _round(ma60.iloc[last]),
        "ma_bullish": bool(bullish),
        "macd_dif": round(float(dif.iloc[last]), 3),
        "macd_dea": round(float(dea.iloc[last]), 3),
        "macd_hist": round(float(hist.iloc[last]), 3),
        "macd_cross": cross,
        "rsi14": round(float(r.iloc[last]), 1),
        "volume_ratio": _round(vr.iloc[last]),
        "high_20d": round(float(close.rolling(20).max().iloc[last]), 2),
        "low_20d": round(float(close.rolling(20).min().iloc[last]), 2),
        # 统计增强（提示词 E）：波动率锚 / 筹码结构 / 量能历史参照，数据不足为 None
        "atr14": _round(a_v),
        "atr_pct": _round(a_v / price * 100) if a_v else None,
        "chip_dev": _round((price / vwap_v - 1) * 100) if vwap_v else None,
        "overhead_pct": _round(overhead_pct(df, price=price), 1),
        "vol_percentile": _round(vol_percentile(df), 1),
    }
