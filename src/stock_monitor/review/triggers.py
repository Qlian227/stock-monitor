"""按验证过的收盘条件回看实际是否触发。不假设成交，不改写分析记录。"""

import json
import math
from bisect import bisect_right
from datetime import date

from ..datasource import history
from .. import styles
from ..db import get_db

_LABELS = {"pending": "待确认", "invalid": "已失效", "expired": "已过期", "triggered": "已触发"}
_SIGNS = {"close_above": "≥", "close_below": "≤"}


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _rule(obj):
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("kind"), str)
        and obj["kind"] in _SIGNS
        and _positive(obj.get("price"))
    )


def _hit(rule, price):
    return price >= rule["price"] if rule["kind"] == "close_above" else price <= rule["price"]


def _records(source, analysis_id):
    sql = """SELECT id, symbol, name, source, strategy_version AS strategy,
                    substr(created_at,1,10) AS day,
                    CASE WHEN json_valid(snapshot) THEN json_extract(snapshot,'$.audit') END AS audit
             FROM analyses WHERE decision='buy' AND strategy_version!='mock' AND source IN ('live','backfill')"""
    args = []
    if source:
        sql += " AND source=?"
        args.append(source)
    if analysis_id is not None:
        sql += " AND id=?"
        args.append(analysis_id)
    with get_db() as db:
        records = db.execute(sql + " ORDER BY created_at,id", args).fetchall()
    seen, rows, duplicates = set(), [], 0
    for record in records:
        row = dict(record)
        try:
            audit = json.loads(row.pop("audit"))
        except (TypeError, ValueError):
            continue
        if not isinstance(audit, dict) or audit.get("quality") != "verified":
            continue
        key = row["source"], row["symbol"], row["strategy"], row["day"]
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        rows.append((row, audit))
    return rows, duplicates


def _check(row, audit, calendar, panel, stocks, positions):
    horizons = styles.spec(row["strategy"]).windows
    row.update(condition="—", event_day=None, returns={str(n): None for n in horizons})
    entry, invalid = audit.get("entry"), audit.get("invalid_if")
    if not _rule(entry) or not _rule(invalid):
        return "pending", "缺少可核验的触发或失效条件"
    length, ratio = entry.get("valid_days"), entry.get("volume_ratio_min")
    if type(length) is not int or not 1 <= length <= 20 or (ratio is not None and not _positive(ratio)):
        return "pending", "有效期或量比条件不完整"
    row["condition"] = f"{length} 日内收盘 {_SIGNS[entry['kind']]} {entry['price']:g}"
    if ratio is not None:
        row["condition"] += f" 且量比 ≥ {ratio:g}"
    row["condition"] += f"，收盘 {_SIGNS[invalid['kind']]} {invalid['price']:g} 失效"
    try:
        asof = date.fromisoformat(audit["asof"]).isoformat()
        day = date.fromisoformat(row["day"]).isoformat()
    except (ValueError, KeyError, TypeError):
        return "pending", "决策或行情日期不完整"
    first = bisect_right(calendar, max(day, asof))
    if asof not in calendar or not panel or row["symbol"] not in stocks:
        return "pending", "缺少决策时行情或对应交易日历"
    i = stocks[row["symbol"]]

    def bar(k):
        if not 0 <= k < len(calendar):
            return None
        col = positions.get(calendar[k])
        if col is None or (k and calendar[k - 1] in positions and col != positions[calendar[k - 1]] + 1):
            return None
        values = tuple(float(a[i, col]) for a in (panel.close, panel.previous, panel.volume))
        return values if all(_positive(v) for v in values) else None

    base = calendar.index(asof)
    prev = bar(base)
    if not prev:
        return "pending", "行情基准日缺少有效收盘"
    # 原始价格阈值遇除权不能直接套用，需要人工确认；触发后的收益按每日参考昨收衔接。
    for k in range(base + 1, first + length):
        if k >= len(calendar):
            return "pending", "等待后续交易日收盘"
        current = bar(k)
        if not current:
            return "pending", f"{calendar[k]} 停牌或行情缺失"
        close, reference, volume = current
        if abs(reference - prev[0]) > history.CLOSE_TOLERANCE:
            return "pending", f"{calendar[k]} 参考昨收不连续，需核对除权或调价"
        prev = current
        if k < first:
            continue
        if _hit(invalid, close):
            row["event_day"] = calendar[k]
            return "invalid", f"收盘 {close:g}，先满足失效条件"
        if not _hit(entry, close):
            continue
        if ratio is not None:
            recent = [bar(j) for j in range(k - 5, k)]
            if not all(recent):
                return "pending", "无法核实此前 5 个交易日的成交量"
            if volume / (sum(b[2] for b in recent) / 5) + 1e-10 < ratio:
                continue
        row["event_day"] = calendar[k]
        factor = 1.0
        for n in range(1, max(horizons) + 1):
            observed = bar(k + n)
            if not observed:
                break
            factor *= observed[0] / observed[1]
            if n in horizons:
                row["returns"][str(n)] = round((factor - 1) * 100, 2)
        return "triggered", f"收盘 {close:g}，条件满足"
    row["event_day"] = calendar[first + length - 1]
    return "expired", "有效期内未满足条件"


def summary(source="live", analysis_id=None):
    """分来源、股票、策略、决策日取首条已验证记录。详情按记录号直接复核。"""
    rows, duplicates = _records(source, analysis_id)
    calendar = history.closed_days() if rows else []
    panel = None
    if calendar:
        try:
            panel = history.panel()
        except (history.HistoryUnavailable, OSError):
            pass
    stocks = {s: i for i, s in enumerate(panel.symbols)} if panel else {}
    positions = {d: j for j, d in enumerate(panel.dates)} if panel else {}
    counts = dict.fromkeys(_LABELS, 0)
    for row, audit in rows:
        status, reason = _check(row, audit, calendar, panel, stocks, positions)
        counts[status] += 1
        row.update(status=status, label=_LABELS[status], reason=reason)
    return {
        "source": source,
        "asof": calendar[-1] if calendar else None,
        "counts": counts,
        "total": len(rows),
        "deduped": duplicates,
        "detail": analysis_id is not None,
        "rows": [row for row, _ in reversed(rows)],
    }
