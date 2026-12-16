"""全市场成交量观察。V3 的形态、股票池和消息均不被此模块修改。

矩阵列为交易日，行是沪深六位代码。量为手，源金额为元，列表中 amount 为亿元。
同日名单仅用于可核实的展示和行业比较，回放不套用最新名单。
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from threading import RLock

import numpy as np

from . import radar, research
from .datasource import history, local

RULES = {
    "首日放量": "前日量倍数不足 2，今日达到 2 倍",
    "较昨日翻倍": "成交量至少为昨日的 2 倍，不要求首次越线",
    "2倍量": "成交量达到前 20 日中位量的 2 倍",
    "3倍量": "量倍数 ≥ 3",
    "5倍量": "量倍数 ≥ 5",
    "10倍量": "量倍数 ≥ 10",
    "连续2日高量": "连续至少 2 日各自达到 2 倍",
    "持续高量": "连续至少 3 日各自达到 2 倍",
    "连续加速": "连续两天较前一日增量至少 50%，今日至少 2 倍量",
    "缩后再放": "此前 5 日曾缩到 0.5 倍以下或等于，今日由不足 1.5 倍上穿至 1.5 倍以上或等于",
    "放量新高": "至少 2 倍量，收盘超过前 20 日最高收盘",
    "放量滞涨": "至少 2 倍量，涨跌幅绝对值不超过 2%",
    "放量未涨": "至少 2 倍量，收平或下跌",
    "高位巨量": "至少 5 倍量，距前 20 日最高收盘不低于 −5% 或此前 5 日累计上涨至少 15%",
    "高位回落": "至少 2 倍量，昨日处在此前高点附近或此前 5 日上涨至少 15%，今日跌至少 3%",
    "放量大跌": "至少 2 倍量且下跌至少 5%",
    "放量破位": "至少 2 倍量，收盘低于前 20 日最低收盘",
    "低位首次巨量": "昨收在此前 60 日收盘区间下 30%，此前 20 日均未达 5 倍量，今日达到 5 倍",
    "低位温和放量": "昨收在此前 60 日收盘区间下 30%，此前 3 日均量为更早 10 日的 1.2 至 2 倍，今日 1.2 至不足 2 倍量且涨跌在 ±3% 内",
    "首日缩量": "昨日量倍数大于 0.5，今日不超过 0.5",
    "较昨日减半": "成交量不超过昨日的一半，不要求首日缩量",
    "0.5倍量": "量倍数 ≤ 0.5",
    "0.3倍量": "量倍数 ≤ 0.3",
    "连续3日缩量": "最近 3 个交易日每天的成交量均低于前一日",
    "连续5日缩量": "最近 5 个交易日每天的成交量均低于前一日",
    "连续3日极缩": "连续至少 3 日量倍数各自不超过 0.5",
    "连续5日极缩": "连续至少 5 日量倍数各自不超过 0.5",
    "上涨缩量": "量倍数 ≤ 0.5 且上涨",
    "下跌缩量": "量倍数 ≤ 0.5 且下跌",
    "放后缩量企稳": "此前 5 日曾达 2 倍量，今日量不超过昨日七成且小于 1 倍，涨跌在 ±2% 内，未破前低",
    **{
        f"{n}日{tag}": f"当日成交量严格{relation}前 {n} 个连续交易日的{extreme}量"
        for n in (20, 60, 120)
        for tag, relation, extreme in (("天量", "超过", "最大"), ("地量", "低于", "最小"))
    },
}
RISK = ("高位巨量", "高位回落", "放量大跌", "放量破位")
MAJOR = ("首日放量", "较昨日翻倍", "3倍量", "缩后再放", "首日缩量", "0.3倍量")
_LOCK = RLock()
_VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
log = logging.getLogger(__name__)


def _runs(mask):
    result = np.zeros(mask.shape, dtype=np.uint16)
    for t in range(mask.shape[1]):
        result[:, t] = mask[:, t] * (1 + result[:, t - 1])
    return result


def features(p, f):
    """只复用 V3 的历史输入。今日成交额过线也可入池，其余质量约束保持不变。"""
    lag, rolling = radar.lag, radar.rolling
    vol, vr, cash = p.volume, f["vr"], f["cash"]
    gross, pct, gap, prior = f["gross"], p.pct_change, f["gap"], f["prior"]
    valid = f["valid"] & np.isfinite(p.amount) & (p.amount > 0)
    coherence = abs(p.previous / lag(p.close) - 1)
    quality = (rolling(valid, 22, np.min) == 1) & (p.high > p.low) & (rolling(coherence, 21, np.max) < 0.05)
    pool = quality & ((cash >= radar.FLOOR) | (p.amount >= radar.FLOOR))
    high, dry = vr >= 2, vr <= 0.5
    streak, dry_streak = _runs(high), _runs(dry)
    prev_vol = lag(vol)
    yesterday = np.divide(vol, prev_vol, where=prev_vol > 0, out=np.full(vol.shape, np.nan))
    decreasing = _runs((vol > 0) & (yesterday < 1))
    index = f["index"]
    floor = lag(rolling(index, 60, np.min))
    span = lag(rolling(index, 60, np.max)) - floor
    complete60 = lag(rolling(f["valid"], 60, np.min)) == 1
    position = np.divide(
        100 * (lag(index) - floor), span, where=(span > 1e-10) & complete60, out=np.full(vol.shape, np.nan)
    )
    trend = lag(rolling(vol, 3, np.mean)) / lag(rolling(vol, 10, np.mean), 4)
    low = position <= 30 + 1e-8
    last5 = lag(rolling(vr, 5, np.max))
    top = (gap >= -5 - 1e-8) | (prior >= 15 - 1e-8)
    flags = {
        "首日放量": high & (lag(vr) < 2),
        "较昨日翻倍": yesterday >= 2,
        "2倍量": high,
        "3倍量": vr >= 3,
        "5倍量": vr >= 5,
        "10倍量": vr >= 10,
        "连续2日高量": streak >= 2,
        "持续高量": streak >= 3,
        "连续加速": high & (yesterday >= 1.5) & (lag(yesterday) >= 1.5),
        "缩后再放": (lag(rolling(vr, 5, np.min)) <= 0.5) & (vr >= 1.5) & (lag(vr) < 1.5),
        "放量新高": high & (gap > 1e-8),
        "放量滞涨": high & (abs(pct) <= 2),
        "放量未涨": high & (pct <= 0),
        "高位巨量": (vr >= 5) & top,
        "高位回落": high & ((lag(gap) >= -5 - 1e-8) | (prior >= 15 - 1e-8)) & (pct <= -3),
        "放量大跌": high & (pct <= -5),
        "放量破位": high & f["low"],
        "低位首次巨量": low & (vr >= 5) & (lag(rolling(vr, 20, np.max)) < 5),
        "低位温和放量": low & (trend >= 1.2) & (trend <= 2) & (vr >= 1.2) & (vr < 2) & (abs(pct) <= 3),
        "首日缩量": dry & (lag(vr) > 0.5),
        "较昨日减半": yesterday <= 0.5,
        "0.5倍量": dry,
        "0.3倍量": vr <= 0.3,
        "连续3日缩量": decreasing >= 3,
        "连续5日缩量": decreasing >= 5,
        "连续3日极缩": dry_streak >= 3,
        "连续5日极缩": dry_streak >= 5,
        "上涨缩量": dry & (pct > 0),
        "下跌缩量": dry & (pct < 0),
        "放后缩量企稳": (last5 >= 2) & (yesterday <= 0.7) & (vr < 1) & (abs(pct) <= 2) & ~f["low"],
    }
    usable = np.where(np.isfinite(vol) & (vol > 0), vol, np.nan)
    for n in (20, 60, 120):
        flags[f"{n}日天量"] = vol > lag(rolling(usable, n, np.max))
        flags[f"{n}日地量"] = vol < lag(rolling(usable, n, np.min))
    # 低额分组不进入正常信号矩阵。仅以位图保留其价格形态，避免常驻第二套矩阵。
    low_bits = np.zeros(vol.shape, dtype=np.uint64)
    for bit, name in enumerate(RULES):
        flag = flags[name]
        low_bits[flag & quality & ~pool] |= 1 << bit
        flags[name] = flag & pool
    risk = np.logical_or.reduce([flags[k] for k in RISK])
    major = np.logical_or.reduce([flags[k] for k in MAJOR])
    return {
        "pool": pool,
        "quality": quality,
        "vr": vr,
        "cash": cash,
        "ar": f["ar"],
        "yday": yesterday,
        "masks": flags,
        "risk": risk,
        "major": major,
        "streak": streak,
        "dry_streak": dry_streak,
        "low_bits": low_bits,
        "position60": position,
        "trend3_10": trend,
        "gross": gross,
        "valid": f["valid"],
    }


def _num(value):
    return float(value) if value is not None and math.isfinite(value) else None


@lru_cache(maxsize=1)
def _excluded_names(path, stamp):
    """仅采用同日有效收盘记录中的明确 ST/退市标记，跨日或缺证据时不回填。"""
    if not stamp:
        return "", frozenset()
    try:
        saved = json.loads(path.read_bytes())
        day = saved["date"]
        blocked = set()
        for r in saved["rows"]:
            try:
                if r.get("f14") and not research.eligible(r):
                    seen = datetime.fromtimestamp(float(r["f124"]), local.CN)
                    if seen.date().isoformat() == day and seen.hour >= 15:
                        blocked.add(r["f12"])
            except (ValueError, TypeError, AttributeError, KeyError, OSError, OverflowError):
                continue
        return day, frozenset(blocked)
    except (ValueError, TypeError, AttributeError, KeyError, OSError, OverflowError):
        return "", frozenset()


def _catalog_days(p, start, stop):
    path = local.close_path("market")
    day, _ = _excluded_names(path, history._stamp(path))
    for j in range(start, stop):
        if j == len(p.dates) - 1 or p.dates[j] == day or radar.member_path(p.dates[j]).exists():
            yield j


def _meta(p, v, t):
    catalog, source = radar.members(p, t)
    active = np.flatnonzero(v["pool"][:, t])
    if len(set(active) & catalog.keys()) < 0.8 * len(active):
        catalog, source = {}, {}
    path = local.close_path("market")
    day, blocked = _excluded_names(path, history._stamp(path))
    if day != p.dates[t]:
        blocked = frozenset()
    indices = [int(i) for i in active if (not catalog or i in catalog) and p.symbols[i] not in blocked]
    sector_ratios = {}
    if catalog:
        for i in indices:
            sector_ratios.setdefault(catalog[i][1], []).append(v["vr"][i, t])
    typical = {k: float(np.median(x)) for k, x in sector_ratios.items() if len(x) >= 10}
    benchmark = float(np.median(v["vr"][indices, t])) if indices else None
    return catalog, source, indices, benchmark, typical, blocked


def _labels(v, i, t):
    bits = int(v["low_bits"][i, t])
    if bits:
        return [name for bit, name in enumerate(RULES) if bits & (1 << bit)]
    return [name for name, mask in v["masks"].items() if mask[i, t]]


def _row(p, f, v, i, t, meta):
    catalog, _, _, market, medians, blocked = meta
    directory_ok = (not catalog or i in catalog) and p.symbols[i] not in blocked
    name, sector = catalog.get(i, ("", ""))
    typical = medians.get(sector)
    labels = _labels(v, i, t) if directory_ok else []
    vr = _num(v["vr"][i, t])
    if not v["quality"][i, t] or not directory_ok:
        tier = "未通过校验"
    elif v["cash"][i, t] >= radar.FLOOR:
        tier = "历史达标"
    elif p.amount[i, t] >= radar.FLOOR:
        tier = "当日新达标"
    else:
        tier = "低流动性"
    return {
        "day": p.dates[t],
        "symbol": p.symbols[i],
        "name": name,
        "sector": sector,
        "close": _num(p.close[i, t]),
        "pct": _num(p.pct_change[i, t]),
        "amount": _num(p.amount[i, t] / 1e8),
        "original_breakout": bool(f["target"][i, t] and directory_ok),
        "prev_vr": _num(v["vr"][i, t - 1]) if t else None,
        "cash": _num(v["cash"][i, t] / 1e8),
        "position60": _num(v["position60"][i, t]),
        "trend3_10": _num(v["trend3_10"][i, t]),
        "volume": _num(p.volume[i, t]),
        "vr": vr,
        "ar": _num(v["ar"][i, t]),
        "yday": _num(v["yday"][i, t]),
        "labels": labels,
        "risk": any(k in labels for k in RISK),
        "gap": _num(f["gap"][i, t]),
        "pos": _num(100 * f["pos"][i, t]),
        "prior": _num(f["prior"][i, t]),
        "tier": tier,
        "streak": int(v["streak"][i, t]),
        "dry_streak": int(v["dry_streak"][i, t]),
        "market_vr": market,
        "sector_vr": typical,
        "vs_market": vr / market if vr and market else None,
        "vs_sector": vr / typical if vr and typical else None,
        "eligible": bool(v["pool"][i, t] and directory_ok),
    }


def daily(p, f, v, t=-1):
    if not -len(p.dates) <= t < len(p.dates):
        raise ValueError("指定日期超出本地日线窗口")
    t %= len(p.dates)
    if t < 21:
        raise history.HistoryUnavailable("至少需要连续 22 个交易日")
    meta = _meta(p, v, t)
    catalog, source, indices, _, _, blocked = meta
    low_indices = [
        int(i)
        for i in np.flatnonzero(v["quality"][:, t] & ~v["pool"][:, t])
        if (not catalog or i in catalog) and p.symbols[i] not in blocked
    ]

    def group(active):
        rows = [_row(p, f, v, i, t, meta) for i in active]
        rows.sort(key=lambda r: (-r["vr"], r["symbol"]))
        counts = dict.fromkeys(RULES, 0)
        for row in rows:
            for label in row["labels"]:
                counts[label] += 1
        return rows, counts

    rows, counts = group(indices)
    low_rows, low_counts = group(low_indices)
    breadth = 100 * sum(r["pct"] > 0 for r in rows) / len(rows) if rows else None
    return {
        "day": p.dates[t],
        "rows": rows,
        "counts": counts,
        "source": source,
        "raw": int(v["pool"][:, t].sum()),
        "pool": len(rows),
        "breadth": breadth,
        "regime": radar.regime(breadth),
        "low_rows": low_rows,
        "low_counts": low_counts,
        "hits": sum(bool(r["labels"]) for r in rows),
    }


def _path_return(f, i, start, end):
    path = f["gross"][i, start + 1 : end + 1]
    if not f["valid"][i, start + 1 : end + 1].all():
        return None
    return _num((path.prod() - 1) * 100)


def tracking(p, f, v, t=-1, *, current=None):
    """同一证券的 20 日跟踪期内重复触发保留起点，不因后来上涨或下跌重选。"""
    if not -len(p.dates) <= t < len(p.dates):
        raise ValueError("指定日期超出本地日线窗口")
    t %= len(p.dates)
    if t < 21:
        return []
    # 仅观察含当日在内的 21 个交易日。窗口更早的触发与到期不改变今天的锚点。
    start = max(21, t - 20)
    recent = v["major"][:, start : t + 1].copy()
    for j in _catalog_days(p, start, t + 1):
        active = _meta(p, v, j)[2]
        available = np.zeros(len(p.symbols), dtype=bool)
        available[active] = True
        recent[:, j - start] &= available
    today = {r["symbol"]: r for r in (current or [])}
    meta = _meta(p, v, t)
    rows = []
    for i in np.flatnonzero(recent.any(axis=1)):
        hits = np.flatnonzero(recent[i]) + start
        begin = int(hits[0])
        row = today.get(p.symbols[i]) or _row(p, f, v, i, t, meta)
        change = _path_return(f, i, begin, t)
        age = t - begin
        negative = bool(
            age
            and change is not None
            and (change <= -5 + 1e-8 or row["pct"] <= -5 or "放量破位" in row["labels"])
        )
        if change is None:
            state = "路径中断"
        elif not row["eligible"]:
            state = "当前不在可比池"
        elif negative:
            state = "负反馈"
        elif not age:
            state = "新触发"
        elif "放量新高" in row["labels"]:
            state = "放量突破"
        elif "放后缩量企稳" in row["labels"]:
            state = "缩量企稳"
        elif "缩后再放" in row["labels"]:
            state = "重新放量"
        elif row["vr"] >= 2:
            state = "维持高量"
        elif row["vr"] <= 0.5:
            state = "缩量观察"
        else:
            state = "回归常量"
        returns = {f"r{h}": _path_return(f, i, begin, begin + h) if age >= h else None for h in (5, 10, 20)}
        more = [p.dates[j] for j in hits[1:]]
        rows.append(
            dict(
                row,
                start=p.dates[begin],
                age=age,
                initial=_labels(v, i, begin),
                later=more,
                initial_vr=float(v["vr"][i, begin]),
                change=change,
                evolution=state,
                negative=negative,
                **returns,
            )
        )
    return sorted(rows, key=lambda r: (not r["negative"], -int(r["risk"]), r["age"], r["symbol"]))


def _ratios(p, i, t):
    metrics = []
    for n in (1, 3, 5, 10, 20, 60, 120):
        window = p.volume[i, max(0, t - n) : t]
        complete = len(window) == n and np.isfinite(window).all() and (window > 0).all()
        median = n >= 20
        base = float((np.median if median else np.mean)(window)) if complete else None
        today = p.volume[i, t]
        valid = base is not None and np.isfinite(today) and today > 0
        metrics.append(
            {
                "label": "昨日量" if n == 1 else f"前{n}日" + ("中位量" if median else "均量"),
                "base": base,
                "ratio": float(today / base) if valid else None,
                "percentile": float(100 * (window <= today).mean()) if valid and median else None,
            }
        )
    return metrics


def _reject(p, f, v, i, t, meta):
    issues = []
    if t < 21:
        issues.append(f"样本不足，当前最多 {t + 1} 日，需连续 22 日")
    if not np.isfinite(p.close[i, t]):
        issues.append("当日无有效日线，可能停牌、未上市或行情缺失")
    if not np.isfinite(p.volume[i, t]) or p.volume[i, t] <= 0:
        issues.append("成交量缺失或为零")
    if not np.isfinite(p.amount[i, t]) or p.amount[i, t] <= 0:
        issues.append("成交额缺失或为零")
    if p.high[i, t] <= p.low[i, t]:
        issues.append("一字行情或日内价格区间无效")
    if t >= 21:
        window = slice(t - 21, t + 1)
        amt = p.amount[i, window]
        if not f["valid"][i, window].all() or not np.isfinite(amt).all() or not (amt > 0).all():
            issues.append("近 22 日价格、量或额记录不完整")
        if (abs(p.previous[i, t - 20 : t + 1] / p.close[i, t - 21 : t] - 1) >= 0.05).any():
            issues.append("参考昨收衔接偏差达到 5%，可能存在除权或价格异常")
    if p.symbols[i] in meta[5]:
        issues.append("同日快照带 ST 或退市标记，已排除")
    elif meta[0] and i not in meta[0]:
        issues.append("未通过同日证券目录核对，可能为 ST、退市标记、无行业或收盘价不符")
    elif v["quality"][i, t] and not v["pool"][i, t]:
        issues.append("前 20 日成交额中位数和当日成交额均低于 5,000 万元，仅列入低流动性观察")
    return issues


def detail(p, f, v, symbol, t=-1):
    if not -len(p.dates) <= t < len(p.dates):
        raise ValueError("指定日期超出本地日线窗口")
    t %= len(p.dates)
    empty = {
        "symbol": symbol,
        "day": p.dates[t],
        "eligible": False,
        "reasons": [],
        "row": None,
        "metrics": [],
        "history": [],
    }
    try:
        i = p.symbols.index(symbol)
    except ValueError:
        return dict(empty, reasons=["未找到当时可用的沪深日线，请核对代码、市场或行情同步状态"])
    if not np.isfinite(p.close[i, : t + 1]).any():
        return dict(empty, reasons=["未找到当时可用的沪深日线，请核对代码、市场或行情同步状态"])
    meta = _meta(p, v, t)
    issues = _reject(p, f, v, i, t, meta)
    row = _row(p, f, v, i, t, meta)
    if not issues and not row["labels"]:
        issues.append("已进入可比池，未命中所列量能条件")
    if not row["eligible"] and not issues:
        issues.append("未通过当日可比池校验")
    events = []
    for j in range(t, -1, -1):
        if not np.isfinite(p.close[i, j]):
            continue
        if j == t:
            events.append(row)
            continue
        earlier = _meta(p, v, j)
        past = _row(p, f, v, i, j, earlier)
        events.append(past)
    return dict(
        empty, eligible=row["eligible"], row=row, reasons=issues, metrics=_ratios(p, i, t), history=events
    )


@lru_cache(maxsize=1)
def _derived(root, files):
    p, f = radar.load((root, files))
    return features(p, f)


def load(key=None):
    """只额外常驻一个窗口的布尔结果，行情和价格因子复用原雷达。"""
    key = key or radar.signature()
    with _LOCK:
        p, f = radar.load(key)
        return p, f, _derived(*key[:2])


def _index(dates, day):
    if not day:
        return len(dates) - 1
    if day not in dates:
        raise history.HistoryUnavailable("所选日期不在本地连续日线窗口")
    return dates.index(day)


def _state(day, latest):
    if day != latest:
        return "ready", "历史收盘观察"
    now = datetime.now(local.CN)
    dates = history.closed_days()
    last = datetime.fromisoformat(day).date()
    uncertain = any(
        date.fromordinal(n).weekday() < 5
        for n in range(last.toordinal() + 1, now.date().toordinal() + int(now.hour >= 16))
    )
    if not dates or dates[-1] != day or uncertain:
        return "stale", "历史日线，最新收盘或休市状态待核实"
    return "ready", "按已收盘日线统计"


def _fingerprint(key):
    return hashlib.sha256((_VERSION + radar._fingerprint(key)).encode()).hexdigest()


@lru_cache(maxsize=2)
def _summary(key, t):
    day = key[1][t][0]
    if t == len(key[1]) - 1:
        path = local.market_dir() / "volume-daily.json"
        try:
            saved = json.loads(path.read_bytes())
            if saved["signature"] == _fingerprint(key) and saved["report"]["day"] == day:
                return saved["report"]
        except (KeyError, ValueError, OSError, TypeError):
            pass
    p, f, v = load(key)
    if p.dates[t] != day:
        raise history.HistoryUnavailable("日线刚更新，请刷新")
    report = daily(p, f, v, t)
    report["tracking"] = tracking(p, f, v, t, current=report["rows"])
    return report


def snapshot(day=""):
    key = radar.signature()
    days = [d for d, _ in key[1]]
    dates = days[21:]
    empty = {
        "state": "empty",
        "message": "连续日线不足 22 日",
        "day": day,
        "dates": dates,
        "rows": [],
        "tracking": [],
        "counts": dict.fromkeys(RULES, 0),
        "pool": 0,
        "raw": 0,
        "low_rows": [],
        "low_counts": dict.fromkeys(RULES, 0),
        "regime": "待核实",
        "breadth": None,
        "source": {},
        "hits": 0,
    }
    if not dates:
        return empty
    try:
        t = _index(days, day)
        with _LOCK:
            report = _summary(key, t)
        state, msg = _state(report["day"], days[-1])
        return dict(report, state=state, message=msg, dates=dates)
    except (OSError, ValueError, IndexError) as exc:
        log.warning("量能观察未就绪 %s", exc)
        return dict(
            empty,
            state="error",
            message=str(exc) if isinstance(exc, history.HistoryUnavailable) else "量能日线暂不可用",
        )


@lru_cache(maxsize=16)
def _one(key, symbol, t):
    p, f, v = load(key)
    return detail(p, f, v, symbol, t)


def diagnose(symbol, day=""):
    key = radar.signature()
    days = [d for d, _ in key[1]]
    try:
        if not days:
            raise history.HistoryUnavailable("尚无本地日线")
        t = _index(days, day)
        with _LOCK:
            if len(days) < 22:
                p = history.panel()
                f = radar.features(p)
                return detail(p, f, features(p, f), symbol, t)
            return _one(key, symbol, t)
    except (OSError, ValueError, IndexError) as exc:
        return {
            "symbol": symbol,
            "day": day,
            "eligible": False,
            "reasons": [str(exc) if isinstance(exc, history.HistoryUnavailable) else "日线未通过校验"],
            "row": None,
            "metrics": [],
            "history": [],
        }


def refresh_daily():
    """仅供调度器。复用各账户共用的最新收盘结果，既不存订阅也不存单股检索。"""
    key = radar.signature()
    if len(key[1]) < 22:
        return
    root = local.market_dir()
    path = root / "volume-daily.json"
    with (root / ".volume.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fingerprint = _fingerprint(key)
        if path.exists():
            try:
                if json.loads(path.read_bytes())["signature"] == fingerprint:
                    return
            except (ValueError, KeyError, TypeError, OSError):
                pass
        with _LOCK:
            report = _summary(key, len(key[1]) - 1)
        if key == radar.signature():
            local.write_json(path, {"signature": fingerprint, "report": report})
