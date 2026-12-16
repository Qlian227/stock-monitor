"""基于当时日线的异动验证。所有选择先于结果构造，停牌缺口不补零。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

from .. import radar

HORIZONS = (1, 5, 20)
BUDGET = 10
COST_BP, SLIPPAGE_BP = 10, 5


def mean(values):
    return float(np.mean(values)) if len(values) else None


def outcomes(p, f, h):
    """相对信号收盘，沿参考昨收链接。取未来日内低点最大不利幅度，含起点。"""
    gross = f["gross"]
    growth = np.ones_like(gross)
    adverse = np.zeros_like(gross)
    for k in range(1, h + 1):
        n = max(gross.shape[1] - k, 0)
        growth[:, n:] = np.nan
        low = growth[:, :n] * (p.low[:, k:] / p.previous[:, k:])
        adverse[:, :n] = np.minimum(adverse[:, :n], 100 * (low - 1))
        growth[:, :n] *= np.where(f["valid"][:, k:], gross[:, k:], np.nan)
    returns = np.round((growth - 1) * 100, 9)
    active = np.isfinite(returns) & f["pool"]
    count = active.sum(axis=0)
    base = np.divide(
        np.where(active, returns, 0).sum(axis=0), count, out=np.full(len(count), np.nan), where=count > 0
    )
    return returns, adverse, base


def execution(p, mask, h, *, cost_bp=COST_BP, slippage_bp=SLIPPAGE_BP):
    """按下个可用开盘近似建仓，持有 h 个交易日后收盘退出。当日新仓不可卖。"""
    i, t = np.nonzero(mask)
    m = len(p.dates)
    limit = np.asarray([0.20 if s.startswith(("30", "68")) else 0.10 for s in p.symbols])[i]
    entry = np.full(len(i), -1)
    for offset in range(1, 6):
        day = np.minimum(t + offset, m - 1)
        price, prev = p.open[i, day], p.previous[i, day]
        cap = np.floor(prev * (1 + limit) * 100 + 0.5000001) / 100
        ok = (entry < 0) & (t + offset < m) & (price > 0) & (price < cap) & (p.volume[i, day] > 0)
        entry[ok] = day[ok]
    have = entry >= 0
    start = np.maximum(entry, 0)
    growth = p.close[i, start] / p.open[i, start]
    net = np.full(len(i), np.nan)
    delay = np.zeros(len(i), dtype=int)
    for k in range(1, h + 6):
        day = np.minimum(start + k, m - 1)
        close, prev = p.close[i, day], p.previous[i, day]
        growth *= np.where(p.volume[i, day] > 0, close / prev, np.nan)
        if k < h:
            continue
        floor = np.floor(prev * (1 - limit) * 100 + 0.5000001) / 100
        ok = have & (start + k < m) & ~np.isfinite(net) & np.isfinite(growth) & (close > floor)
        net[ok] = 100 * (growth[ok] * (1 - (cost_bp + slippage_bp) / 1e4) / (1 + slippage_bp / 1e4) - 1)
        delay[ok] = k - h
    filled = np.isfinite(net)
    gap = 100 * (p.open[i, start] / p.previous[i, start] - 1)
    return {
        "n": int(filled.sum()),
        "entered": int(have.sum()),
        "waiting": int((~have & (t + 5 >= m)).sum()),
        "blocked": int((~have & (t + 5 < m)).sum()),
        "deferred": int((have & (entry > t + 1)).sum()),
        "unclosed": int((have & ~filled).sum()),
        "delayed": int((delay > 0).sum()),
        "net": mean(net[filled]),
        "gap": mean(gap[have]),
    }


def lead(mask, target, valid, h=5):
    """首次预警到下一次突破。只对完整未来窗口计未兑现，完整回看窗口计漏报。"""
    first = np.zeros_like(mask, dtype=np.int16)
    covered = np.zeros_like(mask)
    full = np.ones_like(mask)
    for k in range(1, h + 1):
        first[:, :-k] = np.where(target[:, k:] & (first[:, :-k] == 0), k, first[:, :-k])
        full[:, :-k] &= valid[:, k:]
        covered[:, k:] |= mask[:, :-k]
    full[:, -h:] = False
    eligible = mask & full
    hits = first[eligible & (first > 0)]
    actual = target.copy()
    actual[:, : 21 + h] = False
    return {
        "n": int(eligible.sum()),
        "hits": len(hits),
        "miss": int((actual & ~covered).sum()),
        "targets": int(actual.sum()),
        "unmet": int(eligible.sum()) - len(hits),
        "median": float(np.median(hits)) if len(hits) else None,
    }


def _block_interval(values, times):
    """五个交易日为一块，等概率重采样整块，保留块内所有当日事件。"""
    if not len(values):
        return None
    _, ids = np.unique(times // 5, return_inverse=True)
    counts = np.bincount(ids)
    if len(counts) < 6:
        return None
    sums = np.bincount(ids, weights=values)
    draws = np.random.default_rng(231).integers(len(counts), size=(400, len(counts)))
    return np.percentile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5]).tolist()


def metrics(p, mask, h, outcome, sector_returns):
    returns, adverse, base = outcome
    i, t = np.nonzero(mask)
    ok = np.isfinite(returns[i, t])
    pending = int((t + h >= len(p.dates)).sum())
    i, t = i[ok], t[ok]
    x = returns[i, t]
    diff = x - base[t]
    peers = sector_returns[i, t]
    paired = np.isfinite(peers)
    mid = (len(p.dates) + 21 - h) // 2
    return {
        "n": len(x),
        "days": len(np.unique(t)),
        "pending": pending,
        "missing": int(mask.sum()) - len(x) - pending,
        "win": mean(100 * (x > 0)),
        "avg": mean(x),
        "median": float(np.median(x)) if len(x) else None,
        "p10": float(np.percentile(x, 10)) if len(x) else None,
        "adverse": mean(adverse[i, t]),
        "excess": mean(diff),
        "sector_n": int(paired.sum()),
        "sector": mean((x - peers)[paired]),
        "ci": _block_interval(diff, t),
        "early": mean(diff[t < mid - h]),
        "late": mean(diff[t >= mid]),
        "execution": execution(p, mask, h),
    }


def budget(mask, scores, limit=BUDGET):
    chosen = np.zeros_like(mask)
    for t in range(mask.shape[1]):
        ids = np.flatnonzero(mask[:, t])
        order = np.argsort(-scores[ids, t], kind="stable")
        chosen[ids[order[:limit]], t] = True
    return chosen


def _industry(p, f):
    """仅可追溯的当日目录。冻结当日成员，不要求未来仍留在行业内。"""
    sectors, healthy, groups = {}, np.zeros_like(f["pool"]), []
    for t in range(21, len(p.dates)):
        if t != len(p.dates) - 1 and not radar.member_path(p.dates[t]).exists():
            continue
        daily = radar.daily(p, f, t)
        if not daily["source"]:
            continue
        rows = daily["rows"]
        summary = radar.sectors(p, t, rows)
        sectors[t] = {s["industry"]: s for s in summary}
        positions = {symbol: i for i, symbol in enumerate(p.symbols)}
        by_name = defaultdict(list)
        for r in rows:
            by_name[r["sector"]].append(positions[r["symbol"]])
        for name, ids in by_name.items():
            s = sectors[t][name]
            if len(ids) >= 10:
                groups.append((t, name, ids))
                healthy[ids, t] = s["versus"] > 0 and s["ex_top"] >= 1 and s["median"] > 0
    return sectors, healthy, groups


def _sector_stats(groups, sectors, outcome):
    returns, _, market = outcome
    peers = np.full_like(returns, np.nan)
    carry, robust, spread = [], [], []
    for t, name, ids in groups:
        values = returns[ids, t]
        good = np.isfinite(values)
        if good.sum() >= 10:
            total = values[good].sum()
            peers[ids, t] = (total - values) / (good.sum() - 1)
        if sectors[t][name]["state"] == "扩散":
            if good.all():
                spread.append(float(values.mean() - market[t]))
            next_day = sectors.get(t + 1, {}).get(name)
            if next_day and next_day["n"] >= 10:
                carry.append(100 * (next_day["state"] == "扩散"))
                robust.append(100 * (next_day["ex_top"] >= 1))
    return peers, {
        "n": len(carry),
        "continued": mean(carry),
        "robust": mean(robust),
        "return_n": len(spread),
        "excess": mean(spread),
    }


def news_masks(p, timeline, coverage):
    """可见时点按采集、披露两者较晚者。缺记录表示未知，不能视为无风险。"""
    indices = {s: i for i, s in enumerate(p.symbols)}
    cutoffs = [datetime.fromisoformat(d + " 15:00:00") for d in p.dates]
    known = np.zeros_like(p.close, dtype=bool)
    risk = np.zeros_like(known)
    for row in coverage:
        i = indices.get(row["symbol"])
        if i is not None and row.get("checked_at"):
            check = datetime.fromisoformat(row["checked_at"])
            known[i, bisect_left(cutoffs, check) : bisect_right(cutoffs, check + timedelta(days=3))] = True
    # 版本修订只影响实际可见后的交易日。相同股票的不同公告独立判断再取并集。
    versions = defaultdict(list)
    for idx, row in enumerate(timeline):
        i = indices.get(row["symbol"])
        if i is not None and row.get("visible"):
            stamp = max(row["visible"], row.get("published") or "", row.get("first_seen") or "")
            versions[(i, row.get("key") or idx)].append(
                (datetime.fromisoformat(stamp), bool(row.get("risk")))
            )
    for (i, _), rows in versions.items():
        rows.sort(key=lambda r: r[0])
        for j, (stamp, flag) in enumerate(rows):
            if flag:
                end = bisect_right(cutoffs, stamp + timedelta(days=7))
                if j + 1 < len(rows):
                    end = min(end, bisect_left(cutoffs, rows[j + 1][0]))
                risk[i, bisect_left(cutoffs, stamp) : end] = True
    return known, risk


def matched(p, f, outcome):
    """同日同档正常量对照，至少五只。严格档同时固定形态的非量条件。"""
    returns = outcome[0]
    pct, vr, gap = p.pct_change, f["vr"], f["gap"]
    group = (
        np.arange(len(p.dates))[None, :] * 2
        + np.array([s.startswith(("30", "68")) for s in p.symbols])[:, None]
    )
    for values, edges in ((pct, [-5, -2, 0, 2, 5]), (f["prior"], [-5, 0, 5]), (f["cash"], [2e8, 1e9])):
        group = group * (len(edges) + 1) + np.digitize(values, edges)
    vol = radar.lag(radar.rolling(pct, 20, np.std))
    tight = (group * 3 + np.digitize(vol, [2, 4])) * 3 + np.digitize(gap, [-10, -5])
    ok = f["pool"] & np.isfinite(returns)
    normal = ok & (vr > 0.5) & (vr < 2)
    shapes = {
        "首日放量": True,
        "首日缩量": True,
        "放量未突破且涨跌小": (abs(pct) <= 2) & (gap <= 1e-8),
        "放量冲高回落": (p.high >= 1.03 * p.previous - 1e-9) & (f["pos"] <= 0.3 + 1e-9),
        "缩量靠近前高": (gap >= -5 - 1e-8) & (gap <= 1e-8),
    }
    rows = []
    for name, shape in shapes.items():
        row = {"label": name}
        for key, bins, refs in (("ordinary", group, normal), ("strict", tight, normal & shape)):
            ids = bins[refs]
            count = np.bincount(ids, minlength=int(bins.max()) + 1)
            totals = np.bincount(ids, weights=returns[refs], minlength=len(count))
            sample = ok & f["masks"][name] & (count[bins] >= 5)
            selected = bins[sample]
            base = totals[selected] / count[selected]
            own = returns[sample]
            row[key] = {"n": len(own), "avg": mean(own), "ref": mean(base), "excess": mean(own - base)}
        rows.append(row)
    return rows


def study(p, f, *, timeline=(), coverage=()):
    masks = f["masks"] | f["extra"]
    sectors, healthy, groups = _industry(p, f)
    known, risk = news_masks(p, timeline, coverage)
    n = f["pool"].sum(axis=0)
    wide = ((p.pct_change > 0) & f["pool"]).sum(axis=0) >= 0.35 * np.maximum(n, 1)
    pure = masks["放量未突破且涨跌小"]
    market = pure & wide
    industry = market & healthy
    stages = {
        "原放量突破": masks["原放量突破"],
        "纯量价": pure,
        "加市场": market,
        "加行业": industry,
        "公告有覆盖": industry & known,
        "再排除风险公告": industry & known & ~risk,
    }
    selected = {label: budget(mask, f["vr"]) for label, mask in stages.items()}
    records = []
    for kind, sets in (("规则", masks), ("预算", selected)):
        for label, mask in sets.items():
            repeats = np.zeros_like(mask)
            for k in range(1, 6):
                repeats[:, k:] |= mask[:, :-k]
            records.append(
                {
                    "label": label,
                    "kind": kind,
                    "n": int(mask.sum()),
                    "repeats": int((mask & repeats).sum()),
                    "metrics": {},
                    "lead": lead(mask, f["target"], f["valid"]),
                }
            )
    continuation, controls = None, {}
    for h in HORIZONS:
        outcome = outcomes(p, f, h)
        controls[h] = matched(p, f, outcome)
        peers, stats = _sector_stats(groups, sectors, outcome)
        if h == 5:
            continuation = stats
        for row in records:
            mask = (masks if row["kind"] == "规则" else selected)[row["label"]]
            row["metrics"][h] = metrics(p, mask, h, outcome, peers)
    return {
        "rows": records,
        "controls": controls,
        "first": p.dates[21],
        "last": p.dates[-1],
        "sector_days": len(sectors),
        "coverage": int(known.sum()),
        "continuation": continuation,
        "budget": BUDGET,
        "cost": COST_BP,
        "slippage": SLIPPAGE_BP,
    }
