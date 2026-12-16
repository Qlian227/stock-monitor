"""个股研究的共用事实。相对强度只比较同快照、同产业、有该项报价的标的。"""

import math
from datetime import datetime
from statistics import fmean

import numpy as np

from . import cache, instruments, quotes, research
from .datasource import local, stock
from .indicators import indicators_snapshot


def _finite(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def peers(symbol, snapshot):
    rows = instruments.market_index(snapshot)
    target = rows.get(symbol) or {}
    sector = target.get("f100")
    if not sector or sector == "-" or not research.eligible(target):
        return None
    group = [r for r in rows.values() if r.get("f100") == sector and research.eligible(r)]
    result = {"industry": sector, "day": snapshot["date"]}
    for days, field in ((1, "f3"), (5, "f109"), (20, "f110")):
        own = _finite(target.get(field))
        if own is None:
            continue
        available = [r for r in group if _finite(r.get(field)) is not None]
        values = [r[field] for r in available]
        average = fmean(values)
        ranked = sorted(available, key=lambda r: (-r[field], -(_finite(r.get("f6")) or 0), r["f12"]))
        result[f"rank{days}"] = next(i + 1 for i, r in enumerate(ranked) if r["f12"] == symbol)
        result[f"n{days}"] = len(values)
        result[f"d{days}"] = own
        result[f"gap{days}"] = round(own - average, 2)
        result[f"avg{days}"] = round(average, 2)
        if days == 5:
            result["leaders"] = [{"symbol": r["f12"], "name": r["f14"], "d5": r[field]} for r in ranked[:4]]
    return result


def context_evidence(symbol):
    """实时决策附带可复核的日期、行业对比及选股信号。缺项不编造。"""
    snapshot = cache.peek("listings:market")
    if not snapshot:
        return []
    lines = []
    group = peers(symbol, snapshot)
    if group:
        for n in (5, 20):
            size = group.get(f"n{n}", 0)
            if size >= 3:
                lines.append(
                    f"{group['day']} {group['industry']}近{n}日涨幅排名 "
                    f"{group[f'rank{n}']}/{size}，相对行业等权均值 {group[f'gap{n}']:+.2f} 个百分点"
                )
    sig = research.signals(symbol)
    if sig and sig["rows"]:
        event = sig["rows"][0]
        lines.append(f"截至 {sig['day']} 近20日形态 " + "、".join(event["flags"]))
        if event.get("drop") is not None:
            lines.append(
                f"低点至峰值 +{event['rise']:.2f}%，峰后最大回撤 {event['drop']:.2f}%，"
                f"相对该峰值 {event['from_peak']:+.2f}%"
            )
    return lines


def technicals(frame):
    """短历史仅显示可计算的指标；历史最高点与最大回撤的时间顺序不可反转。"""
    prices = frame.close.to_numpy(dtype=float)
    close = float(prices[-1])
    data = indicators_snapshot(frame) or {}
    for n in (5, 20, 60):
        data[f"ma{n}"] = round(float(prices[-n:].mean()), 4) if len(prices) >= n else None
    if len(prices) >= 21:
        window = prices[-21:]
        data["gain20"] = round(100 * (close / window[0] - 1), 2)
        data["gap_high"] = round(100 * (close / window.max() - 1), 2)
        data["drawdown20"] = round(float((window / np.maximum.accumulate(window) - 1).min()) * 100, 2)
        data["above_ma20"] = round(100 * (close / window[-20:].mean() - 1), 2)
    return data


def _observations(data, group):
    items = []
    if data.get("above_ma20") is not None:
        items.append(
            f"收盘价较 MA20 {data['above_ma20']:+.2f}%，近 20 日最大收盘回撤 {data['drawdown20']:.2f}%。"
        )
    if group and group.get("n5", 0) >= 3 and group.get("n20", 0) >= 3:
        a, b = group["gap5"], group["gap20"]
        description = "两个周期的相对表现方向相反。" if a * b < 0 else ""
        items.append(
            f"近 5 日和 20 日涨幅分别高于行业均值 {a:+.2f} 和 {b:+.2f} 个百分点。{description}"
            if a > 0 and b > 0
            else f"相对行业均值，近 5 日与 20 日分别为 {a:+.2f} 和 {b:+.2f} 个百分点。{description}"
        )
    if data.get("volume_ratio") is not None:
        items.append(f"最近收盘日成交量为此前 5 日日均量的 {data['volume_ratio']:.2f} 倍。")
    if data.get("ma60") is None:
        items.append("可用日线不足 60 根，长期均线暂不可用。")
    return items


def candles(symbol):
    """日线与指标独立缓存，不持久化尚未就绪的同行和形态信息。"""
    frame = stock.closed_daily(symbol)
    if frame.empty:
        raise ValueError("没有可核实日线")
    bars = [
        {
            "date": str(r.date),
            **{k: round(float(getattr(r, k)), 4) for k in ("open", "close", "high", "low", "volume")},
        }
        for r in frame.itertuples(index=False)
    ]
    return {
        "day": bars[-1]["date"],
        "source": frame.attrs.get("source") or "单股日线",
        "technical": technicals(frame),
        "bars": bars,
    }


def facts(symbol, chart=None):
    chart = chart or candles(symbol)
    snapshot = cache.peek("listings:market")
    group = peers(symbol, snapshot) if snapshot else None
    sig = research.signals(symbol)
    aligned = sig and tuple(b["date"] for b in chart["bars"][-21:]) == tuple(sig["dates"])
    return {
        **chart,
        "peers": group,
        "signals": sig["rows"] if aligned else [],
        "covered": bool(aligned and sig["covered"]),
        "observations": _observations(chart["technical"], group),
    }


def market_quote(symbol, snapshot):
    row = instruments.market_index(snapshot).get(symbol)
    if row and (q := quotes.market_price(row, snapshot["date"])):
        return {
            "price": q["price"],
            "move": q["pct_change"],
            "name": row["f14"],
            "industry": row.get("f100"),
            "source": q["source"],
            "time": _time(q["quote_time"]) or snapshot["date"],
            "stale": q["stale"],
            "turnover": _finite(row.get("f8")),
            "amount": _finite(row.get("f6")),
            "net": _finite(row.get("f62")),
        }


def quote(symbol):
    spot = cache.cached(f"spot:{symbol}", 5, lambda: stock.fetch_spot(symbol))
    q = quotes.for_display(spot)
    if not q:
        raise ValueError("报价时间或价格无效")
    return {
        "price": q["price"],
        "move": q["pct_change"],
        "stale": q["stale"],
        "name": spot.get("name"),
        "amount": _finite(spot.get("amount")),
        "source": spot.get("source") or "单股行情",
        "time": _time(spot.get("quote_time")),
    }


def _time(ts):
    if _finite(ts) and 0 < ts < 4_102_444_800:
        return datetime.fromtimestamp(ts, local.CN).strftime("%Y-%m-%d %H:%M:%S")
    return None
