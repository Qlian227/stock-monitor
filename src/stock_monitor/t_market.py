"""可回放的做 T 市场层。仅使用报价时刻已结束的五分钟采样和此前完整交易日。"""

import math
import statistics as stats
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal


@dataclass(frozen=True)
class Bar:
    minute: int  # 开盘后累计交易分钟，扣除午休
    price: float
    shares: float  # 累计股数
    amount: float  # 累计元


def money(v):
    return float(Decimal(str(v)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def validate(rows, complete=False):
    if complete and len(rows) != 48 or not 0 < len(rows) <= 48:
        raise ValueError("缺少连续分时")
    vol = amt = 0
    for i, b in enumerate(rows, 1):
        if (
            b.minute != i * 5
            or not all(positive(v) for v in (b.price, b.shares, b.amount))
            or money(b.price) != b.price
            or b.shares < vol
            or b.amount < amt
            or not 0.45 <= b.amount / b.shares / b.price <= 1.8
        ):
            raise ValueError("分时序列、成交单位或价格异常")
        vol, amt = b.shares, b.amount


def check_limits(px, prev, limits):
    down, up = limits
    if (
        not all(positive(v) and money(v) == v for v in (px, prev, down, up))
        or not down < prev < up
        or not down <= px <= up
        or not any(
            money(Decimal(str(prev)) * (1 - Decimal(str(k)))) == down
            and money(Decimal(str(prev)) * (1 + Decimal(str(k)))) == up
            for k in (0.05, 0.10, 0.20, 0.30)
        )
    ):
        raise ValueError("无法核对当日价格边界")


def study(px, prev, limits, bars, prior):
    """支撑与压力取实际成交观察点。过去同一时段的可达幅度只做上界，不预测成交。"""
    check_limits(px, prev, limits)
    validate(bars)
    if len(bars) < 3 or len(prior) < 3:
        raise ValueError("分时样本不足")
    for day in prior:
        validate(day, True)
    down, up = limits
    if any(not down <= b.price <= up for b in bars):
        raise ValueError("日内采样超出有效边界")
    i = len(bars)
    last = bars[-1]
    left = 240 - last.minute
    mid = money(last.amount / last.shares)
    if not down - 0.02 <= mid <= up + 0.02:
        raise ValueError("均价超界")
    prices = [v.price for v in bars]
    recent = prices[-6:]
    median = money(stats.median(recent))
    # 交易日按开市分钟对齐。分位统计基于历史当时价格，不能用今天的未来路径。
    moves = []
    for day in prior:
        deflections = [x.price / day[i - 1].price - 1 for x in day[i - 1 : i + 11]]
        moves.append(
            (-min(deflections), max(deflections), max(deflections) - min(deflections))
        )
    caps = [stats.quantiles(a, n=4, method="inclusive")[2] for a in zip(*moves)]
    v = [b.shares for b in bars]
    delta = v[-1] - v[-2]
    base = (v[-2] - (v[-5] if i >= 5 else v[0])) / min(3, i - 2)
    vol_ratio = round(delta / base, 2) if base > 0 else None
    # 只从已观测到的价位取两端，尽量靠近近期成交区的上下四分位。
    points = {
        **{x: "近三十分钟内采样" for x in recent},
        mid: "累计成交均价",
        median: "近期价格中位数",
    }
    q1, _, q3 = stats.quantiles(recent, n=4, method="inclusive")
    lows = [p for p in points if down < p < px and px - p <= px * caps[0] + 1e-8]
    highs = [p for p in points if px < p < up and p - px <= px * caps[1] + 1e-8]
    pairs = [
        (l, h)
        for l in lows
        for h in highs
        if 0.02 - 1e-8 <= h - l <= px * caps[2] + 1e-8
    ]
    low = high = stop = ceiling = None
    reason = ""
    if left <= 15:
        reason = "接近收盘，不再研究新开往返"
    elif px in limits or delta <= 0:
        reason = "触及价格边界或最近一段无成交"
    elif not pairs:
        reason = "现价两侧缺少同时满足历史波幅和盘中结构的价位"
    else:
        low, high = min(pairs, key=lambda t: (abs(t[0] - q1) + abs(t[1] - q3), t))
        stop = max(down, money(low - max(0.01, (high - low) / 2)))
        ceiling = min(up, money(high + max(0.01, (high - low) / 2)))
        if not down <= stop < low < px < high < ceiling <= up:
            raise ValueError("风险边界异常")
    support = {}
    if low is not None:
        # 分别验证两个方向。触及一端后再观测到另一端，先后顺序不可交换。
        for side in ("long", "reverse"):
            hits = 0
            for day in prior:
                series = [x.price / day[i - 1].price * px for x in day[i - 1 : i + 11]]
                for j, x in enumerate(series[1:4], 1):
                    if (
                        side == "long"
                        and x <= low
                        and max(series[j:]) >= high
                        or side == "reverse"
                        and x >= high
                        and min(series[j:]) <= low
                    ):
                        hits += 1
                        break
            support[side] = hits
    facts = {
        "price": f"现价 {px:g} 元，昨收 {prev:g} 元，当日价格边界 {down:g} 至 {up:g} 元",
        "vwap": f"累计成交均价 {mid:g} 元，现价偏离 {100 * (px / mid - 1):+.2f}%",
        "swing": f"已结束五分钟采样价范围 {min(prices):g} 至 {max(prices):g} 元，最近 {len(recent)} 点中位 {median:g} 元",
        "path": f"最近 {len(recent)} 个五分钟收价依次为 "
        + "、".join(f"{p:g}" for p in recent)
        + " 元",
        "volume": f"最近五分钟成交约 {delta:.0f} 股"
        + (
            f"，为此前 {min(3, i - 2)} 段均量的 {vol_ratio:g} 倍"
            if vol_ratio is not None
            else ""
        ),
        "time": f"采样时剩余 {left} 个交易分钟，历史对照窗口 {min(60, left)} 分钟",
        "reach": f"前 {len(prior)} 个完整样本日同时段，最大下探和上行幅度的上四分位分别为 {100 * caps[0]:.2f}% 和 {100 * caps[1]:.2f}%，区间振幅上四分位 {100 * caps[2]:.2f}%",
    }
    if low is not None:
        facts["sequence"] = (
            f"历史同窗按相同相对价差，前三个采样先触一端、窗口内再到另一端，先低后高 {support['long']}/{len(prior)} 天，先高后低 {support['reverse']}/{len(prior)} 天。仅核对路径，未验证成交"
        )
        facts["structure"] = (
            f"下沿 {low:g} 元取自{points[low]}，上沿 {high:g} 元取自{points[high]}，每股毛差 {money(high - low):g} 元"
        )
    else:
        facts["structure"] = reason
    return dict(
        anchor=px,
        prev_close=prev,
        limits=list(limits),
        low=low,
        high=high,
        stop=stop,
        ceiling=ceiling,
        minute=last.minute,
        vwap=mid,
        remaining=left,
        reason=reason,
        facts=facts,
        support=support,
        price_path=prices,
        volume_ratio=vol_ratio,
        observed_range=[min(prices), max(prices)],
    )


def touch(p, price):
    """首次观察与风险越界分开。没有成交记录时不得触发所谓止损。"""
    if (
        not positive(price)
        or p["low"] is None
        or not p["limits"][0] <= price <= p["limits"][1]
    ):
        return None
    if price <= p["stop"] or price >= p["ceiling"]:
        return "invalid"
    if price <= p["low"]:
        return "dip_buy"
    if price >= p["high"]:
        return "rally_sell"
    return None


def net(buy, sell, qty, fees):
    return money((Decimal(str(sell)) - Decimal(str(buy))) * qty - Decimal(str(fees)))


def turned(p, side, touched, px):
    # 第一次触及只进入观察。价格须反向回到区间内部，未越过中点，保留反向空间。
    middle = (p["high"] + p["low"]) / 2
    if side == "long":
        return p["stop"] < touched <= p["low"] < px < middle
    return middle < px < p["high"] <= touched < p["ceiling"]
