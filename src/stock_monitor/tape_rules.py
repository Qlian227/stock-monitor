"""盘中观察规则。成交额为元，成交量为手，所有时钟为上海交易所时间。"""
import math
import threading
from collections import Counter, defaultdict
from datetime import datetime
from statistics import median

import numpy as np

from .datasource import history, local

LABELS = {
    "heavy_amount": "累计高成交额", "burst": "五分钟突放", "dry": "连续缩额",
    "stall": "放量滞涨", "fade": "量增回落", "revive": "缩后再放",
    "late": "尾盘放大", "auction": "集合竞价成交额异常",
}
VOLUME_LABELS = ("累计2倍量", "累计3倍量", "累计5倍量", "累计10倍量", "较昨日翻倍",
                 "首次倍量", "放量未涨", "放量下跌")
_CONTEXT_LOCK = threading.Lock()
_context = (None, None)
VERSION = "tape-v3.1"
FMT = "%Y-%m-%d %H:%M:%S"


def session(minute):
    if minute == 565:
        return "开盘竞价结果"
    if 570 <= minute <= 690:
        return "上午连续竞价"
    if 780 <= minute < 897:
        return "下午连续竞价"
    if minute == 897:
        return "收盘竞价起点"
    if minute == 900:
        return "收盘竞价结果"
    return None


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and abs(value) < 1e18 else None


def normalize(snapshot, now):
    """隔离旧报价、单位错误、停牌、乱序代码。缺量可用额，缺额仍可展示价格。"""
    day, source = now.date().isoformat(), snapshot.get("source")
    minute = now.hour * 60 + now.minute
    if not source or snapshot.get("date") != day or not session(minute):
        raise ValueError("行情来源或交易日期、时段无效")
    result, ages, rejected, valid = {}, [], Counter(), []
    for row in snapshot["rows"]:
        symbol, stamp = row.get("f12"), row.get("f124")
        if not isinstance(symbol, str) or not symbol.isascii() or not symbol.isdigit() or len(symbol) != 6:
            rejected["代码异常"] += 1
            continue
        if row.get("source", source) != source or symbol in result:
            raise ValueError("快照重复或混用来源")
        if type(stamp) is not int or not 0 <= now.timestamp() - stamp <= 100:
            rejected["超时或未来"] += 1
            continue
        when = datetime.fromtimestamp(stamp, local.CN)
        if when.date() != now.date() or session(when.hour * 60 + when.minute) != session(minute):
            rejected["时段错位"] += 1
            continue
        price, change, hi, lo, prev = (number(row.get(k)) for k in ("f2", "f3", "f15", "f16", "f18"))
        if row.get("halted") or row.get("f5") == 0 or row.get("f6") == 0:
            rejected["停牌或零成交"] += 1
            continue
        if (not price or price <= 0 or change is None or not row.get("f14")
                or (hi is not None and hi < price) or (lo is not None and not 0 < lo <= price)
                or (prev is not None and (prev <= 0 or abs((price / prev - 1) * 100 - change) > .03))):
            rejected["价格异常"] += 1
            continue
        lots, yuan, issue = local.turnover(row.get("f5"), row.get("f6"), lo, hi)
        if (issue or row.get("unit_error") or row.get("volume_unit", "手") != "手"
                or row.get("amount_unit", "元") != "元"):
            rejected["量额口径异常"] += 1
            continue
        if minute == 897 and not (lots and yuan):
            rejected["缺竞价起点量额"] += 1
            continue
        ages.append(int(now.timestamp() - stamp))
        valid.append(row)
        result[symbol] = dict(symbol=symbol, name=row["f14"], industry=row.get("f100") or "",
                              price=price, pct_change=change, prev_close=prev, high=hi, low=lo,
                              volume=lots, amount=yuan, volume_unit="手", amount_unit="元",
                              vwap=yuan / (lots * 100) if yuan and lots and hi and lo else None,
                              quote_time=stamp, asof=when.strftime(FMT), source=source)
    missing = {k: sum(q.get(k) is None for q in result.values())
               for k in ("volume", "amount", "high", "low", "prev_close")}
    info = dict(coverage=len(result), requested=snapshot.get("requested", len(snapshot["rows"])),
                rejected=dict(rejected), missing=missing, source=source, session=session(minute),
                industry_day=snapshot.get("industry_day", day),
                ages=dict(median=median(ages) if ages else None, maximum=max(ages, default=None)))
    return result, valid, info


def complete_count(market):
    """按同一只证券核对量、额和价格，不能把不同股票的完整字段相加。"""
    return sum(all(q[k] is not None for k in ("amount", "volume", "price", "prev_close", "high", "low"))
               for q in market.values())


def daily_context(days):
    """只读前一交易日及之前的连续日线。缺 25 日不推断此前五日热度。"""
    if len(days) < 20:
        return {}
    try:
        panel = history.panel(days[-1], bars=25)
    except (history.HistoryUnavailable, OSError):
        return {}
    n = len(panel.dates)
    if n < 20 or tuple(days[-n:]) != panel.dates:
        return {}
    # history.panel 返回按文件签名缓存的只读对象，更换任一日线会产生新对象。
    global _context
    with _CONTEXT_LOCK:
        if _context[0] is not panel:
            _context = (panel, _references(panel))
        return _context[1]


def _references(panel):
    n = len(panel.dates)
    amounts = panel.amount
    base = np.median(amounts[:, -20:], axis=1)
    good = np.isfinite(base) & (base > 0) & (amounts[:, -20:] > 0).all(axis=1)
    good &= (np.abs(panel.previous[:, -19:] / panel.close[:, -20:-1] - 1) < .05).all(axis=1)
    volume_ready = np.zeros(len(base), dtype=bool)
    if n >= 21:
        volumes = panel.volume[:, -21:]
        volume_ready = (np.isfinite(volumes) & (volumes > 0)
                        & np.isfinite(amounts[:, -21:]) & (amounts[:, -21:] > 0)).all(axis=1)
        volume_ready &= (np.abs(panel.previous[:, -20:] / panel.close[:, -21:-1] - 1) < .05).all(axis=1)
        vol_base = np.median(volumes[:, 1:], axis=1)
        prior_base = np.median(volumes[:, :-1], axis=1)
    if n >= 25:
        ratios = np.stack([amounts[:, j] / np.median(amounts[:, j-20:j], axis=1)
                           for j in range(n-5, n)], axis=1)
        vols = np.stack([panel.volume[:, j] / np.median(panel.volume[:, j-20:j], axis=1)
                         for j in range(n-5, n)], axis=1)
        week = (np.prod(1 + panel.pct_change[:, -5:] / 100, axis=1) - 1) * 100
    result = {}
    for i in np.flatnonzero(good):
        item = dict(daily_base=float(base[i]), heat="五日资料不足", prior_dry=None,
                    prior_high=float(panel.close[i, -20:].max()), prior_close=float(panel.close[i, -1]))
        if volume_ready[i]:
            item.update(volume_base_20=float(vol_base[i]), yesterday_volume=float(volumes[i, -1]),
                        previous_vr=float(volumes[i, -1] / prior_base[i]))
        if n >= 25 and np.isfinite(ratios[i]).all() and np.isfinite(week[i]):
            item.update(peak_5d=float(max(ratios[i])), pct_5d=float(week[i]),
                        heat="近期新热" if max(ratios[i]) < 2 and abs(week[i]) <= 5 else "近期已活跃或波动较大",
                        prior_dry=bool(min(vols[i]) <= .5) if np.isfinite(vols[i]).all() else None)
        result[panel.symbols[i]] = item
    return result


def enrich(market, context):
    groups = defaultdict(list)
    for code, q in market.items():
        ref = context.get(code)
        q.update(daily_ratio=None, heat="日线不足或不在可比池", sector_median=None)
        if "ST" in q["name"].upper() or "退" in q["name"]:
            q["volume_issue"] = "ST 或退市标记"
            continue
        if not ref:
            q["volume_issue"] = "日线不连续、量额不足或昨收衔接异常"
            continue
        if q["prev_close"] and abs(q["prev_close"] / ref["prior_close"] - 1) >= .05:
            q["volume_issue"] = "昨收衔接偏差达到 5%"
            continue
        low = ref["daily_base"] < 5e7
        if low and (q["amount"] or 0) < 5e7:
            q["volume_issue"] = "前20日中位额及当日累计额均未达5000万元"
            continue
        q.update(ref, low_liquidity=low, liquidity="当日达线 · 历史流动性低" if low else "历史中位额达线")
        if q["amount"]:
            q["daily_ratio"] = q["amount"] / ref["daily_base"]
        if not low and q["industry"] and q["industry"] != "-":
            groups[q["industry"]].append(q["pct_change"])
    typical = {name: median(values) for name, values in groups.items() if len(values) >= 10}
    for q in market.values():
        q["sector_median"] = typical.get(q["industry"])


def segment(q, previous, minute, samples, prior_ratios):
    """相邻端点相减。收盘竞价需 14:57 的独立端点，不能拼接 14:55。"""
    q.update(ratio=None, cum_ratio=None, volume_ratio=None, delta_amount=None, delta_volume=None,
             sample_count=len(samples), interval_issue=None)
    if not q["amount"]:
        q["interval_issue"] = "缺成交额"
        return
    if minute == 565:
        delta, lots = q["amount"], q["volume"]
    else:
        if previous is None:
            q["interval_issue"] = "缺同源相邻端点"
            return
        seconds = q["quote_time"] - previous["stamp"]
        if minute == 900:
            # 两端是撮合前后的实际累计值，源时间保留到秒，不假设相距恰好三分钟。
            start = datetime.fromtimestamp(previous["stamp"], local.CN)
            end = datetime.fromtimestamp(q["quote_time"], local.CN)
            if (start.date() != end.date() or (start.hour, start.minute) != (14, 57)
                    or (end.hour, end.minute) != (15, 0) or not q["volume"] or not previous["volume"]):
                q["interval_issue"] = "竞价量或时点无效"
                return
        elif abs(seconds - 300) > 40:
            q["interval_issue"] = "时距偏离"
            return
        delta = q["amount"] - previous["amount"]
        lots = q["volume"] - previous["volume"] if q["volume"] and previous["volume"] else None
        if delta <= 0 or (lots is not None and lots <= 0):
            q["interval_issue"] = "零成交或累计回退"
            return
        if local.turnover(lots, delta, q["low"], q["high"])[2]:
            q["interval_issue"] = "区间均价越界"
            return
        q.update(previous_price=previous["price"], previous_vwap=previous["vwap"])
    q.update(delta_amount=delta, delta_volume=lots)
    if len(samples) < 20:
        q["interval_issue"] = "同时间样本不足"
        return
    base = median(s["delta"] for s in samples)
    cumulative = median(s["amount"] for s in samples)
    if base < 100000 or cumulative < 100000:
        q["interval_issue"] = "同刻基数过小"
        return
    q.update(amount_base=base, cumulative_base=cumulative, ratio=delta / base,
             cum_ratio=q["amount"] / cumulative, prior_ratios=prior_ratios)
    if lots and all(s["lots"] for s in samples):
        q["volume_base"] = median(s["lots"] for s in samples)
        q["volume_ratio"] = lots / q["volume_base"]


def signals(q, minute, broad=False):
    """None 表示当前不能判定，False 表示反证，True 表示此刻满足。"""
    flags = dict.fromkeys(LABELS)
    if q["daily_ratio"] is None or minute == 897 or q.get("low_liquidity"):
        return flags
    if minute in (565, 900):
        if q.get("ratio") is not None:
            flags["auction"] = q["ratio"] >= 3
        return flags
    flags["heavy_amount"] = q["daily_ratio"] >= 2
    if q.get("ratio") is None:
        return flags
    ratio, cum, change = q["ratio"], q["cum_ratio"], q["pct_change"]
    price, high, low, prev = q["price"], q["high"], q["low"], q["prev_close"]
    if high is None or low is None or prev is None or high <= low:
        return flags
    if abs(change) >= (19.7 if q["symbol"].startswith(("30", "68")) else 9.7):
        return flags
    burst = ratio >= 3 and cum >= 1.5
    flags["burst"] = burst
    if minute >= 870:
        flags["late"] = burst
    if minute >= 600 and len(q["prior_ratios"]) == 2 and not broad:
        flags["dry"] = (max(*q["prior_ratios"], ratio) <= .5 and cum <= .65
                        and change > -3)
    vol = q.get("volume_ratio")
    if vol is not None:
        flags["stall"] = vol >= 3 and abs(change) <= 2 and price <= q["prior_high"]
        hi, ref, last, lo = (round(v * 100) for v in (high, prev, price, low))
        flags["fade"] = vol >= 2 and hi * 100 >= ref * 103 and (last - lo) * 10 <= (hi - lo) * 3
        if (q.get("prior_dry") and q["sector_median"] is not None and q.get("previous_vwap")
                and q.get("vwap")):
            flags["revive"] = (vol >= 1.5 and change > max(0, q["sector_median"])
                               and q["previous_price"] <= q["previous_vwap"] and price > q["vwap"])
    return flags


def cumulative_volume(q, minute):
    """只比较已经发生的量，不把未结束交易日的低成交判作缩量。"""
    q.update(daily_volume_ratio=None, vs_yesterday=None, volume_labels=[])
    issue = q.get("volume_issue")
    if not issue:
        if minute in (565, 897):
            issue = "竞价起点不作连续交易判断"
        elif not q.get("amount") or not q.get("volume") or q.get("daily_ratio") is None:
            issue = "缺有效累计量额"
        elif not q.get("prev_close") or not q.get("high") or not q.get("low"):
            issue = "缺昨收或高低价"
        elif q["high"] <= q["low"]:
            issue = "日内一字或价格区间为零"
        elif not q.get("volume_base_20") or not q.get("yesterday_volume"):
            issue = "需此前21日连续有效量额及昨收衔接"
    q["volume_issue"] = issue
    if issue:
        return
    vr = q["volume"] / q["volume_base_20"]
    yday = q["volume"] / q["yesterday_volume"]
    pct = q["pct_change"]
    labels = [f"累计{n}倍量" for n in (2, 3, 5, 10) if vr >= n]
    if yday >= 2:
        labels.append("较昨日翻倍")
    if vr >= 2:
        if q["previous_vr"] < 2:
            labels.append("首次倍量")
        if pct <= 0:
            labels.append("放量未涨")
        if pct <= -5:
            labels.append("放量下跌")
    q.update(daily_volume_ratio=vr, vs_yesterday=yday, volume_labels=labels,
             volume_risk=bool(labels and (q["low_liquidity"] or pct <= -5 or vr >= 5)))
