"""市场研究和条件选股。板块按同一快照比较，个股形态仅使用已收盘日线。"""
import math

import numpy as np

from . import cache
from .datasource import history, listings

LABELS = {"swing": "冲高回撤", "shrink": "缩量回调", "stable": "初步企稳", "breakout": "放量突破"}
_EPS = 1e-9


def _number(n):
    return n if type(n) in (float, int) and math.isfinite(n) else None


def _changes(row):
    return {"d1": _number(row["f3"]), "d5": _number(row.get("f109")), "d20": _number(row.get("f110"))}


def eligible(row):
    name = row.get("f14") or ""
    return bool(name) and "ST" not in name.upper() and "退" not in name


def _preceding(longer, shorter):
    # 区间收益要相除，避免把最新一段涨幅重复算作“持续走强”。
    if longer is not None and shorter is not None and shorter > -100:
        return 100 * (longer - shorter) / (100 + shorter)
    return None


def _identity(row):
    return {"code": row["f12"], "name": row["f14"], "kind": "industry" if row["level"] == "2" else "concept"}


def _direction(row):
    changes = _changes(row)
    day, week = changes["d1"], changes["d5"]
    prev4 = _preceding(week, day)
    prev15 = _preceding(changes["d20"], week)
    up, down = _number(row.get("f104")), _number(row.get("f105"))
    total = up + down if up is not None and down is not None and min(up, down) >= 0 else 0
    breadth = 100 * up / total if total else None
    status = "常态"
    if (total >= 5 and day is not None and day >= 2 and prev4 is not None
            and prev4 <= 2 + _EPS and breadth >= 60):
        status = "启动"
    elif total >= 5 and day is not None and day > 0 and breadth <= 40:
        status = "分化"
    elif prev15 is not None and week >= 3 and prev15 + _EPS >= 3:
        status = "持续走强"
    elif week is not None and week >= 5:
        status = "近周走强"
    elif prev15 is not None and week <= -2 and prev15 + _EPS >= 5:
        status = "强势回调"
    return {**_identity(row), "source": row.get("source", "东财"), "industry_day": row.get("industry_day"), **changes, "up": up, "down": down, "net": _number(row.get("f62")),
            "day": listings.quote_day(row), "status": status, "breadth": breadth, "prev4": prev4, "prev15": prev15}


def directions(*, compact=False, code=None):
    describe = _identity if compact else _direction
    return [describe(r) for r in listings.board_quotes() if (code is None or r["f12"] == code)
            and r["level"] in ("2", "concept") and not r["f14"].startswith("昨日")]


def radar(limit=5, *, cached_only=True, snapshot=None):
    """首页只用已有板块行情，不阻塞等待外网。"""
    boards = snapshot if snapshot is not None else (cache.peek("listings:boards") if cached_only else listings.board_quotes())
    rows = [r for r in boards or () if r["level"] == "2" and _number(r.get("f109")) is not None]
    return [_direction(r) for r in sorted(rows, key=lambda r: -r["f109"])[:limit]]


def leaders(code):
    if code not in listings.board_levels():
        raise ValueError("没有这个板块")
    members = listings.constituents(code, "f3", None)
    dates = [listings.quote_day(r) for r in members]
    day = max(dates)
    return {"day": day, "rows": [
        {"symbol": r["f12"], "name": r["f14"], "price": r["f2"], **_changes(r),
         "amount": _number(r.get("f6")), "cap": _number(r.get("f20"))}
        for r, date in zip(members, dates) if date == day and eligible(r)
    ]}


def _pivots(prices):
    """每个候选峰值的前低、后低均严格排除峰值日。相同低点取靠峰值一侧。"""
    days = np.arange(prices.shape[1])
    prefix = np.minimum.accumulate(prices, axis=1)
    suffix = np.minimum.accumulate(prices[:, ::-1], axis=1)[:, ::-1]
    low = np.maximum.accumulate(np.where(prices == prefix, days, 0), axis=1)[:, :-2]
    trough = np.minimum.accumulate(np.where(prices == suffix, days, len(days))[:, ::-1], axis=1)[:, ::-1][:, 2:]
    peak = prices[:, 1:-1]
    return low, trough, 100 * (peak / prefix[:, :-2] - 1), 100 * (1 - suffix[:, 2:] / peak)


def _events(prices, pivots, rise, drop):
    """只在达到两道门槛的峰值中选最大回撤，同幅选前期涨幅更大的。"""
    low, trough, gains, falls = pivots
    qualified = (gains + _EPS >= rise) & (falls + _EPS >= drop)
    best = np.where(qualified, falls, -1).max(axis=1)
    idx = np.where(qualified & (falls == best[:, None]), gains, -1).argmax(axis=1)
    rows = np.arange(len(prices))
    start = low[rows, idx]
    end = trough[rows, idx]
    last = prices[:, -1]
    return {"low": start, "peak": idx + 1, "trough": end, "rise": gains[rows, idx], "drop": best,
            "from_peak": 100 * (last / prices[rows, idx + 1] - 1),
            "rebound": 100 * (last / prices[rows, end] - 1)}


def _event_row(events, i):
    return {k: v[i].item() if events["drop"][i] >= 0 else None for k, v in events.items()}


def find_swing(prices, min_rise, min_drop):
    """单股票与市场筛选使用相同的峰谷定义。"""
    if len(prices) < 3:
        return None
    array = np.asarray([prices], dtype=float)
    events = _events(array, _pivots(array), min_rise, min_drop)
    return _event_row(events, 0) if events["drop"][0] >= 0 else None


class _Indicators:
    """每批行情计算一次全市场峰谷、成交量和均线。"""

    def __init__(self, prices, volumes):
        self.prices = prices
        self.pivots = _pivots(prices)
        self.volume_ratio = volumes[:, -3:].mean(axis=1) / volumes[:, -8:-3].mean(axis=1)
        self.breakout_ratio = volumes[:, -1] / volumes[:, -6:-1].mean(axis=1)
        self.prior_high = prices[:, :-1].max(axis=1)
        self.ma5 = prices[:, -5:].mean(axis=1)

    def classify(self, rise, drop):
        events = _events(self.prices, self.pivots, rise, drop)
        last = self.prices[:, -1]
        age = self.prices.shape[1] - 1 - events["trough"]
        swing = events["drop"] >= 0
        trough = self.prices[np.arange(len(last)), events["trough"]]
        still = swing & (events["from_peak"] <= -drop + _EPS)
        shrink = still & (events["peak"] < self.prices.shape[1] - 3) & (self.volume_ratio <= .70 + _EPS)
        stable = (swing & (age >= 3) & (self.prices[:, -3:].min(axis=1) > trough + _EPS) &
                  (last + _EPS >= self.ma5) & (events["from_peak"] < -_EPS))
        breakout = (last > self.prior_high + _EPS) & (self.breakout_ratio + _EPS >= 1.5)
        masks = {"swing": swing, "shrink": shrink, "stable": stable, "breakout": breakout}
        return events, masks, still


def patterns(close, volume, *, rise=20, drop=10):
    """复盘与选股共用的历史形态。输入 [样本数, 21] 矩阵，最后一列即信号日。"""
    close, volume = np.asarray(close, dtype=float), np.asarray(volume, dtype=float)
    if close.ndim != 2 or close.shape[1] != 21 or close.shape != volume.shape:
        raise ValueError("需要等长的 21 日收盘价与成交量")
    if not all(np.isfinite(v).all() and (v > 0).all() for v in (close, volume)):
        raise ValueError("请先过滤交易记录不完整的股票")
    return _Indicators(close, volume).classify(rise, drop)[1]


class Month(_Indicators):
    """包含股票代码和名称的月度快照，分页时仅序列化当前页。"""

    def __init__(self, dates, stocks, prices, volumes, snapshot_day):
        super().__init__(prices, volumes)
        self.dates, self.stocks = dates, stocks
        self.snapshot_day = snapshot_day
        self.search = [(s["symbol"] + s["name"] + s["industry"]).casefold() for s in stocks]
        self.indices = {s["symbol"]: i for i, s in enumerate(stocks)}
        self.default = self.classify(20, 10)
        self.counts = {k: int(mask.sum()) for k, mask in self.default[1].items()}

    def row(self, i, events, masks):
        event = _event_row(events, i)
        return {**self.stocks[i], **event, "prices": self.prices[i].round(4).tolist(),
                "days_since_low": len(self.dates) - 1 - event["trough"] if event["trough"] is not None else None,
                "volume_ratio": float(self.volume_ratio[i]), "ma5": float(self.ma5[i]),
                "breakout_ratio": float(self.breakout_ratio[i]), "prior_high": float(self.prior_high[i]),
                "flags": [LABELS[k] for k, mask in masks.items() if mask[i]]}


def monthly_series(progress, *, sync=True):
    snapshot = cache.peek("listings:market") or listings.last_close()
    if not snapshot and sync:
        snapshot = listings.market_snapshot()
    if not snapshot:
        raise ValueError("市场行情尚未就绪")
    expected = history.expected_day(snapshot)
    if expected and snapshot["date"] < expected:
        raise ValueError("市场行情早于最新收盘日")
    window = history.window(snapshot["date"], bars=21, progress=progress, sync=sync)
    quotes = {q["f12"]: q for q in snapshot["rows"] if eligible(q)}
    indices, stocks = [], []
    valid = (window.complete & np.isfinite(window.close).all(axis=1) & (window.close > 0).all(axis=1)
             & np.isfinite(window.volume).all(axis=1) & (window.volume > 0).all(axis=1))
    for i in np.flatnonzero(valid):
        symbol = window.symbols[i]
        quote = quotes.get(symbol)
        if quote is None or (_number(quote.get("f2")) or 0) <= 0:
            continue
        if (window.dates[-1] == snapshot["date"]
                and abs(window.close[i, -1] - quote["f2"]) > history.CLOSE_TOLERANCE):
            continue
        indices.append(i)
        stocks.append({"symbol": symbol, "name": quote["f14"], "industry": quote.get("f100") or "其他"})
    if not stocks or len(stocks) < .85 * len(snapshot["rows"]):
        raise ValueError("历史记录与行情重叠不足")
    return Month(window.dates, stocks, window.close[indices], window.volume[indices], snapshot["date"])


def screen(month, mode="swing", rise=20, drop=10, q="", still=False, sort=None, page=1, page_size=30, allowed=None):
    """按市场范围和搜索词计算各形态数量。放量突破独立于前期冲高条件。"""
    events, masks, deep = month.default if (rise, drop) == (20, 10) else month.classify(rise, drop)
    scope = np.ones(len(month.stocks), dtype=bool)
    if allowed is not None:
        scope[:] = False
        scope[[month.indices[s] for s in allowed if s in month.indices]] = True
    if query := q.casefold().strip():
        scope &= np.fromiter((query in s for s in month.search), dtype=bool)
    selected = {k: m & deep if still and k != "breakout" else m for k, m in masks.items()}
    pool = {k: m & scope for k, m in selected.items()}
    counts = {k: int(mask.sum()) for k, mask in pool.items()}
    matches = np.flatnonzero(pool[mode])
    sort = sort or ("volume" if mode == "shrink" else "drop")
    if mode == "breakout":
        keys = -month.breakout_ratio if sort != "gain" else -month.prices[:, -1] / month.prior_high
    elif sort == "volume":
        keys = month.volume_ratio
    else:
        keys = events["from_peak"] if sort == "from_peak" else -events[sort]
    matches = matches[np.argsort(keys[matches], kind="stable")]
    start = (page - 1) * page_size
    return {"dates": month.dates, "coverage": len(month.stocks), "total": len(matches), "page": page,
            "page_size": page_size, "counts": counts, "scope_size": int(scope.sum()),
            "market_total": int(selected[mode].sum()),
            "rows": [month.row(i, events, masks) for i in matches[start:start + page_size]]}


def current_month():
    """盘中仍可使用上一交易日的信号，收盘后不再命中过期窗口。"""
    month = cache.peek("research:month")
    if month:
        snapshot = cache.peek("listings:market")
        day = snapshot["date"] if snapshot else month.snapshot_day
        if month.dates[-1] < day <= history.cutoff() or month.dates[-1] < (history.status()["last_day"] or ""):
            cache.invalidate("research:month")
            return None
    return month


def signals(symbol=None, limit=5, *, watching=()):
    """首页与个股页只读取已计算的信号，不触发同步。"""
    month = current_month()
    if month is None:
        return None
    covered = symbol in month.indices
    rows = []
    if symbol is None and limit > 0:
        rows = screen(month, page_size=limit)["rows"]
    elif covered:
        i = month.indices[symbol]
        events, masks, _ = month.default
        if any(mask[i] for mask in masks.values()):
            rows = [month.row(i, events, masks)]
    result = {"day": month.dates[-1], "dates": month.dates, "counts": month.counts,
              "covered": covered, "rows": rows}
    if watching:
        indices = [month.indices[code] for code in watching if code in month.indices]
        result["watch_n"] = len(indices)
        result["watch"] = {k:int(m[indices].sum()) for k,m in month.default[1].items()}
    return result
