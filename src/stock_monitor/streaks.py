"""沪深收盘连涨、连跌及连板。保留交易日矩阵中的缺口。"""

import json
from datetime import date, timedelta

import numpy as np

from . import radar
from .datasource import history, listings, local

LABELS = {"up": "连续上涨", "down": "连续下跌", "limit_up": "连续涨停", "limit_down": "连续跌停"}
MAX_DAYS = 60


def _tail(mask):
    # 只数直到最后一个交易日仍在延续的那一段。
    return np.logical_and.accumulate(mask[:, ::-1], axis=1).sum(axis=1)


def measure(p):
    start = max(0, len(p.dates) - MAX_DAYS)
    close, prev = p.close[:, start:], p.previous[:, start:]
    valid = (
        np.isfinite(close)
        & np.isfinite(prev)
        & (close > 0)
        & (prev > 0)
        & np.isfinite(p.volume[:, start:])
        & (p.volume[:, start:] > 0)
    )

    # 仅用分为单位的有效报价，避免浮点误差与银行家舍入。
    def cents(price):
        scaled = np.where(valid, price, 0) * 100
        return np.rint(scaled).astype(np.int64), np.abs(scaled - np.rint(scaled)) < 1e-6

    c, ok_c = cents(close)
    b, ok_b = cents(prev)
    valid &= ok_c & ok_b
    growth = np.array([s.startswith(("30", "68")) for s in p.symbols])[:, None]
    rate = np.where(growth, 20, 10)
    upper = np.maximum(b + 1, (b * (100 + rate) + 50) // 100)
    lower = np.maximum(1, np.minimum(b - 1, (b * (100 - rate) + 50) // 100))
    # 首次出现后至少经过五个交易日。复牌日可以开启新一段。
    first = np.argmax(np.isfinite(p.close), axis=1)[:, None]
    seasoned = np.arange(start, len(p.dates)) >= first + 5
    # 旧主板 ST 比例依赖逐日身份，缺少历史身份时保守排除。
    current_rules = np.array(p.dates[start:]) >= "2026-07-06"
    eligible = valid & seasoned & (growth | current_rules)
    high, low = p.high[:, start:], p.low[:, start:]
    eligible &= (high <= upper / 100 + 1e-7) & (low >= lower / 100 - 1e-7)
    return (
        {
            "up": _tail(valid & (c > b)),
            "down": _tail(valid & (c < b)),
            "limit_up": _tail(eligible & (c == upper) & (c > b)),
            "limit_down": _tail(eligible & (c == lower) & (c < b)),
        },
        valid,
        eligible,
    )


def _names(p):
    members, _ = radar.members(p, -1)
    try:
        directory = json.loads(listings.directory_path().read_bytes())["stocks"]
    except (OSError, ValueError, TypeError, KeyError):
        directory = {}
    for i, code in enumerate(p.symbols):
        item = directory.get(code) if isinstance(directory, dict) else None
        if i not in members and isinstance(item, list) and item and isinstance(item[0], str):
            members[i] = (item[0], "")
    return members


def report(kind, days, query, page):
    calendar = history.closed_days()
    if not calendar:
        raise history.HistoryUnavailable("尚无已确认的收盘交易日历")
    p = history.panel(calendar[-1])
    dates = p.dates[-MAX_DAYS:]
    if tuple(calendar[-len(dates) :]) != dates:
        raise history.HistoryUnavailable("日线与收盘日历不一致")
    # 日历本身漏日且目录仍有对应行情时，禁止越过它计算。
    known = set(calendar)
    cutoff = history.cutoff()
    if any(
        p.dates[0] <= f.stem <= cutoff and f.stem not in known
        for f in (local.market_dir() / "market-days").glob("*.csv")
    ):
        raise history.HistoryUnavailable("发现交易日历以外的日线，请先核对同步状态")
    lengths, valid, eligible = measure(p)
    names = _names(p)
    needle = query.casefold()
    matches = np.array(
        [
            needle in code or needle in (names.get(i, ("", ""))[0] or "").casefold()
            for i, code in enumerate(p.symbols)
        ]
    )
    counts = {key: int(np.count_nonzero(matches & (v >= days))) for key, v in lengths.items()}
    selected = lengths[kind]
    indices = np.flatnonzero(matches & (selected >= days))
    size = 40
    pages = max(1, (len(indices) + size - 1) // size)
    page = min(page, pages)
    limit_span = min(len(dates), max(0, len(p.dates) - 5))
    rows = []
    for i in indices:
        n = int(selected[i])
        name, industry = names.get(i, ("", ""))
        returns = p.close[i, -n:] / p.previous[i, -n:]
        rows.append(
            {
                "symbol": p.symbols[i],
                "name": name,
                "industry": industry,
                "length": n,
                "start": dates[-n],
                "close": p.close[i, -1],
                "daily": (returns[-1] - 1) * 100,
                "change": (returns.prod() - 1) * 100,
                "bounded": n == len(dates) or (kind.startswith("limit") and n == limit_span),
                "index": i,
            }
        )
    rows.sort(key=lambda r: (-r["length"], -abs(r["change"]), r["symbol"]))
    rows = rows[(page - 1) * size : page * size]
    for row in rows:
        i, n = row.pop("index"), row["length"]
        row["evidence"] = list(zip(dates[-n:], p.previous[i, -n:], p.close[i, -n:], p.pct_change[i, -n:]))
    expected = date.fromisoformat(cutoff)
    while expected.weekday() >= 5:
        expected -= timedelta(days=1)
    return {
        "older": dates[-1] < expected.isoformat(),
        "asof": dates[-1],
        "coverage": int(valid[:, -1].sum()),
        "limit_coverage": int(eligible[:, -1].sum()),
        "span": len(dates),
        "limit_span": limit_span,
        "counts": counts,
        "rows": rows,
        "page": page,
        "pages": pages,
    }
