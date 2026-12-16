"""成交量行业比较。先核对每个交易日的成分，再计算连续可比成员的份额。"""
from collections import defaultdict
from functools import lru_cache
from statistics import median
from threading import RLock

import numpy as np

from . import radar, tape
from .datasource import history

_LOCK = RLock()


def _empty(day, message, *, state="empty", pool=0, coverage=0):
    return dict(day=day, asof=day, source="", state=state, message=message, coverage=coverage,
                pool=pool, sectors=[], market=dict(n=0, hot_pct=None, median_vr=None))


def _catalog(p, v, t):
    mapping, info = radar.members(p, t)
    if (not mapping or info.get("date") != p.dates[t]
            or info.get("industry_day", p.dates[t]) != p.dates[t]):
        return {}, {}
    # 价格、停牌和行业名只按当日校验，不把新目录反向套到旧日期。
    active = np.flatnonzero(v["pool"][:, t])
    rows = {}
    for i in active:
        if i not in mapping:
            continue
        name, sector = mapping[i]
        if (not sector or sector == "-" or not name or "ST" in name.upper() or "退" in name
                or not np.isfinite(v["vr"][i, t]) or not p.amount[i, t] > 0):
            continue
        symbol = p.symbols[i]
        rows[symbol] = dict(symbol=symbol, name=name, sector=sector, pct=float(p.pct_change[i, t]),
                            vr=float(v["vr"][i, t]), amount=float(p.amount[i, t]),
                            first=bool(v["masks"]["首日放量"][i, t]), day=p.dates[t], asof=p.dates[t])
    return rows, info


def _common(frames):
    """每个窗口按同一批证券固定全池分母。剔除最大成分时仍使用同一分母。"""
    common = set(frames[0])
    for rows in frames[1:]:
        common.intersection_update(rows)
    keep = sorted(code for code in common if all(rows[code]["sector"] == frames[0][code]["sector"]
                                                  for rows in frames[1:]))
    groups = defaultdict(list)
    for code in keep:
        groups[frames[0][code]["sector"]].append(code)
    totals = [sum(rows[c]["amount"] for c in keep) for rows in frames]
    return groups, totals


def _share(frames, common, sector, top):
    groups, totals = common
    codes = groups.get(sector, ())
    if not codes or not all(totals):
        return len(codes), None, None
    shares, rest = [], []
    for rows, total in zip(frames, totals):
        amount = sum(rows[c]["amount"] for c in codes)
        shares.append(amount / total)
        if top in codes:
            rest.append((amount - rows[top]["amount"]) / total)

    def relative(values):
        return values[0] * (len(values)-1) / sum(values[1:]) if sum(values[1:]) > 0 else None

    return len(codes), relative(shares), relative(rest) if rest else None


def _leaders(records):
    # 同一批采到的证券视作同时出现，不用报价秒差伪造先后。
    records.sort(key=lambda r: (r["asof"][:16], -r["vr"], r["symbol"]))
    if not records:
        return [], []
    first = records[0]["asof"][:16]
    def batch(same):
        return [{k: r[k] for k in ("symbol", "name", "day", "asof", "vr")}
                for r in records if (r["asof"][:16] == first) == same][:5]
    return batch(True), batch(False)


def _summarize(frames, *, live):
    current = frames[0]
    market_rate = sum(r["vr"] >= 2 for r in current.values()) * 100 / len(current)
    market_med = median(r["vr"] for r in current.values())
    totals = sum(r["amount"] for r in current.values())
    grouped = defaultdict(list)
    for row in current.values():
        grouped[row["sector"]].append(row)
    panels = {n: _common(frames[:n]) for n in range(2, len(frames)+1)}
    sectors = []
    for name, rows in grouped.items():
        n = len(rows)
        count = sum(r["vr"] >= 2 for r in rows)
        rate = count * 100 / n
        med = median(r["vr"] for r in rows)
        pct = median(r["pct"] for r in rows)
        amount = sum(r["amount"] for r in rows)
        top = max(rows, key=lambda r: (r["amount"], r["symbol"]))["symbol"]
        sample_days = max((k for k, (groups, _) in panels.items() if groups.get(name)), default=1)
        prev_n, prev_ratio, prev_ex_top = _share(frames[:2], panels[2], name, top) if 2 in panels else (0,None,None)
        share_n, ratio, ex_top = _share(frames, panels[6], name, top) if 6 in panels else (0,None,None)
        new3 = None
        if live:
            observed = [dict(r, asof=r["onset"]) for r in rows if r["vr"] >= 2 and r["onset"]]
        else:
            window = min(3, sample_days)
            codes = panels[window][0][name] if window >= 2 else [r["symbol"] for r in rows]
            first_by_symbol = {}
            for frame in reversed(frames[:window]):
                for code in codes:
                    if frame[code]["first"]:
                        first_by_symbol.setdefault(code, frame[code])
            observed = list(first_by_symbol.values())
            if window == 3:
                new3 = len(observed)
        first_batch, followers = _leaders(observed)
        enough = n >= 10
        broad = enough and count >= 3 and rate > market_rate
        weak = broad and pct <= 0
        concentrated = share_n >= 10 and ratio is not None and ex_top is not None and ratio >= 1.2 and ex_top < 1
        strong = (broad and pct > 0 and bool(followers) and len(observed) >= 3 and not concentrated
                  and (live or (share_n >= 10 and ex_top is not None and ex_top >= 1)))
        if not enough:
            state = "小样本"
        elif weak:
            state = "价弱量强"
        elif concentrated:
            state = "头部集中"
        elif strong:
            state = "先后扩散"
        elif broad:
            state = "量能活跃待确认"
        else:
            state = "观察"
        sectors.append(dict(industry=name, n=n, hot=count, hot_pct=rate,
                            first=sum(r["first"] for r in rows),
                            triple=sum(r["vr"] >= 3 for r in rows), five=sum(r["vr"] >= 5 for r in rows),
                            quiet=sum(r["vr"] >= 2 and r["pct"] <= 0 for r in rows), new3=new3,
                            median_vr=med, median_pct=pct, relative=rate-market_rate,
                            vs_market=med/market_med if market_med else None, share=100*amount/totals,
                            ratio=ratio, ex_top=ex_top, top=top, prev_ratio=prev_ratio,
                            prev_ex_top=prev_ex_top, prev_n=prev_n, state=state, weak=weak, strong=strong,
                            first_batch=first_batch, followers=followers, sample_days=sample_days,
                            share_n=share_n))
    sectors.sort(key=lambda row: (row["n"] < 10, -row["hot_pct"], -row["n"], row["industry"]))
    return sectors, dict(n=len(current), hot_pct=market_rate, median_vr=market_med)


def daily(p, f, v, t=-1):
    if not -len(p.dates) <= t < len(p.dates):
        return _empty("", "指定日期不在日线窗口")
    t %= len(p.dates)
    day = p.dates[t]
    pool = int(v["pool"][:, t].sum())
    frames, source = [], ""
    for j in range(t, max(-1, t-6), -1):
        rows, info = _catalog(p, v, j)
        if not rows or len(rows) < .8 * int(v["pool"][:, j].sum()):
            if not frames:
                return _empty(day, "当日行业归档缺失或可比覆盖不足八成", pool=pool, coverage=len(rows))
            break
        if not frames:
            source = info.get("source") or "当日行业归档"
        frames.append(rows)
    sectors, market = _summarize(frames, live=False)
    return dict(day=day, asof=day, state="ready", coverage=len(frames[0]), pool=pool, sectors=sectors,
                market=market, source=source, message=f"连续可核验行业目录 {len(frames)} / 6 日，缺失日期不回填")


@lru_cache(maxsize=2)
def _snapshot(signature, day):
    from . import volume
    p, f, v = volume.load(signature)
    if day and day not in p.dates:
        return _empty(day, "指定日期没有已核验收盘数据")
    return daily(p, f, v, p.dates.index(day) if day else -1)


def snapshot(day=""):
    try:
        with _LOCK:
            return _snapshot(radar.signature(), day)
    except (history.HistoryUnavailable, OSError, ValueError):
        return _empty(day, "收盘日线或行业目录尚未就绪")


def live(feed=None):
    feed = tape.latest() if feed is None else feed
    day = feed.get("day")
    market = tape.volume_market(feed)
    if not market:
        return _empty(day, "等待有效盘中量价采样", state="stale" if feed.get("state") == "stale" else "empty")
    now = tape._now()
    usable = sum(q.get("source") == feed.get("source")
                 and 0 <= now.timestamp() - (q.get("quote_time") or 0) <= 100
                 for q in feed.get("market", {}).values())
    if usable < .8 * (feed.get("requested") or len(feed.get("market", {}))):
        return _empty(day, "当前有效行情覆盖不足八成，暂停行业比较", pool=len(market))
    if feed.get("industry_day") != day:
        return _empty(day, "缺当日行业映射，不能据旧分类确认扩散", pool=len(market))
    rows = {}
    for symbol, q in market.items():
        sector = q.get("industry")
        if not sector or sector == "-" or q.get("industry_day") != day:
            continue
        onset = q.get("double_seen")
        if (not onset or not onset.startswith(day+" ") or onset > feed["asof"]
                or onset[11:13] < "13" <= now.strftime("%H")):
            onset = None
        rows[symbol] = dict(day=day, symbol=symbol, name=q["name"], sector=sector, amount=q["amount"],
                            vr=q["daily_volume_ratio"], first="首次倍量" in q["volume_labels"],
                            pct=q["pct_change"], onset=onset)
    if len(rows) < .8 * len(market):
        return _empty(day, "当日行业可比覆盖不足八成", pool=len(market), coverage=len(rows))
    sectors, benchmark = _summarize([rows], live=True)
    return dict(day=day, asof=feed["asof"], source=feed["source"], state="ready",
                message="当日同源累计量，同一分钟算同一批。无历史同刻行业份额时不与全天比较",
                coverage=len(rows), pool=len(market), sectors=sectors, market=benchmark)
