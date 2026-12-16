"""量能事件的事后统计。按事件日构造样本及行情环境，不回填当下行业。"""

from __future__ import annotations

import logging
from functools import lru_cache
from threading import Lock

import numpy as np

from .. import radar, volume
from .radar import mean

HORIZONS = (1, 5, 10, 20)
_LOCK = Lock()
log = logging.getLogger(__name__)


def _metrics(values, lows, benchmark, times, h, end):
    matured = times + h <= end
    ok = matured & np.isfinite(values)
    x = values[ok]
    return {
        "n": len(x),
        "days": len(np.unique(times[ok])),
        "pending": int((~matured).sum()),
        "missing": int((matured & ~ok).sum()),
        "win": mean(100 * (x > 1e-8)),
        "avg": mean(x),
        "median": float(np.median(x)) if len(x) else None,
        "adverse": mean(lows[ok]),
        "excess": mean(x - benchmark[times[ok]]),
    }


def study(p, f, v, t=-1):
    """截断时只读取 t 及以前，不用 t 之后的价格计算待成熟事件。"""
    if not -len(p.dates) <= t < len(p.dates):
        raise ValueError("日期超出日线窗口")
    t %= len(p.dates)
    if t < 21:
        raise ValueError("需要连续 22 个交易日")
    stop = t + 1
    pool = v["pool"][:, :stop].copy()
    catalog_days = 0
    for j in volume._catalog_days(p, 21, stop):
        names, meta, active, _, _, _ = volume._meta(p, v, j)
        pool[:, j] = False
        pool[active, j] = True
        if names and meta:
            catalog_days += 1
    active = pool.sum(axis=0)
    width = np.divide(
        100 * ((p.pct_change[:, :stop] > 0) & pool).sum(axis=0),
        active,
        out=np.full(stop, np.nan),
        where=active > 0,
    )
    regimes = {"普涨": width > 65, "分化": (width >= 35) & (width <= 65), "普跌": width < 35}
    events = {k: np.nonzero(mask[:, :stop] & pool) for k, mask in v["masks"].items()}
    records = {
        k: {"label": k, "n": len(indices[0]), "metrics": {}, "regimes": []} for k, indices in events.items()
    }

    # 一个前向遍历同时评估四个期限，不为每个特征复制全市场收益矩阵。
    growth = np.ones(pool.shape)
    adverse = np.zeros(pool.shape)
    for h in range(1, max(HORIZONS) + 1):
        n = stop - h
        end = pool[:, :n]
        future = slice(h, stop)
        low = growth[:, :n] * (p.low[:, future] / p.previous[:, future])
        adverse[:, :n] = np.minimum(adverse[:, :n], 100 * (low - 1))
        growth[:, :n] *= np.where(f["valid"][:, future], f["gross"][:, future], np.nan)
        if h not in HORIZONS:
            continue
        returns = np.full_like(growth, np.nan)
        returns[:, :n] = np.round(100 * (growth[:, :n] - 1), 9)
        known = end & np.isfinite(returns[:, :n])
        count = known.sum(axis=0)
        base = np.divide(
            np.where(known, returns[:, :n], 0).sum(axis=0), count, out=np.full(n, np.nan), where=count > 0
        )
        for k, (ids, times) in events.items():
            values = returns[ids, times]
            lows = adverse[ids, times]
            records[k]["metrics"][str(h)] = _metrics(values, lows, base, times, h, t)
            if h == 5:
                for name, flags in regimes.items():
                    sample = flags[times]
                    stats = _metrics(values[sample], lows[sample], base, times[sample], h, t)
                    records[k]["regimes"].append(dict(stats, regime=name))
    return {
        "first": p.dates[21],
        "last": p.dates[t],
        "rows": list(records.values()),
        "catalog_days": catalog_days,
        "days": stop - 21,
    }


@lru_cache(maxsize=2)
def _cached(key, t):
    p, f, v = volume.load(key)
    return study(p, f, v, t)


def report(day=""):
    key = radar.signature()
    dates = [d for d, _ in key[1]]
    empty = {"rows": [], "first": "", "last": day, "catalog_days": 0, "days": 0}
    if len(dates) < 22:
        return dict(empty, state="empty", message="可用连续日线不足 22 日")
    try:
        t = volume._index(dates, day)
        with _LOCK:
            result = _cached(key, t)
        state, _ = volume._state(result["last"], dates[-1])
        return dict(
            result,
            state=state,
            message=f"有同日目录的交易日 {result['catalog_days']}/{result['days']}，其余按历史量价池计算。",
        )
    except (OSError, ValueError, IndexError) as exc:
        log.warning("量能事件验证暂不可用 %s", exc)
        return dict(empty, state="error", message="所选时点的量能历史未就绪")
