"""按交易日跟踪决策。复用全市场收盘面板，单股缺历史时每轮每个代码只取一次。"""

import logging
import math
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .. import cache
from ..datasource import history, kline, stock
from ..db import get_db, now, today

log = logging.getLogger(__name__)


def index_history() -> pd.DataFrame:
    return cache.cached("csi300_hist", 300, lambda: kline.fetch_kline("sh000300", bars=250, fq=""))


def _prices(frame, cutoff):
    return {
        str(day): float(price)
        for day, price in zip(frame.date, frame.close)
        if str(day) <= cutoff and pd.notna(price) and math.isfinite(price) and price > 0
    }


def _local_returns(panel, i, start, length):
    """从 D 收盘起按每日参考昨收衔接。缺失任一日后停止，不能用复牌日补停牌日。"""
    base = float(panel.close[i, start])
    if not (math.isfinite(base) and base > 0):
        return None, {}, False
    ratio, values = 1.0, {}
    for n in range(1, length):
        reference = float(panel.previous[i, start + n])
        close = float(panel.close[i, start + n])
        if not (math.isfinite(reference) and math.isfinite(close) and reference > 0 and close > 0):
            return base, values, False
        ratio *= close / reference
        if n in (1, 5, 20):
            values[n] = round(100 * (ratio - 1), 2)
    return base, values, True


def _external_returns(series, window):
    """前复权价的分子分母必须来自同一条价格序列，不能混用原始盘中报价。"""
    base = series.get(window[0])
    values = {}
    if base:
        # 日历少一天与个股少一天都会错位。逐日比对，分歧前的结果仍可用。
        observed = sorted(day for day in series if window[0] < day <= window[-1])
        for n, (key, actual) in enumerate(zip(window[1:], observed), 1):
            if key != actual:
                break
            if n in (1, 5, 20):
                values[n] = round(100 * (series[key] / base - 1), 2)
    return base, values


def _outcomes(rows):
    if not rows:
        return []
    cutoff = history.cutoff()
    try:
        panel = history.panel()
        indices = {s: i for i, s in enumerate(panel.symbols)}
        positions = {d: i for i, d in enumerate(panel.dates)}
    except (history.HistoryUnavailable, OSError):
        panel, indices, positions = None, {}, {}
    try:
        index = _prices(index_history(), cutoff)
    except Exception as exc:
        log.warning("本轮缺少沪深300收盘数据: %s", type(exc).__name__)
        index = {}
    # 只能用独立的交易日历。单只股票的 K 线无法区分休市和停牌。
    confirmed = set(history.closed_days()).union(positions)
    days = confirmed.union(index)
    dates = sorted(day for day in days if day <= cutoff)[-140:]
    grouped = defaultdict(list)
    for row in rows:
        price = row.get("price_at_decision")
        if not price or not math.isfinite(price) or price <= 0:
            continue
        day = row["created_at"][:10]
        start = bisect_right(dates, day) - 1
        if start < 0 or start >= len(dates) - 1:
            continue
        # 回填只在确定的交易日发生。基准源缺日时不能擅自移到上一次收盘。
        if row.get("source") == "backfill" and dates[start] != day:
            continue
        grouped[row["symbol"]].append((row, dates[start : start + 21]))

    def calculate(item):
        symbol, records = item
        i = indices.get(symbol)
        result, remote = [], None
        for row, window in records:
            start = positions.get(window[0])
            horizon = 20 if len(window) > 20 else 5 if len(window) > 5 else 1
            known = {
                n: row[f"t{n}_pct"] for n in (1, 5, 20) if n <= horizon and row.get(f"t{n}_pct") is not None
            }
            extend = True
            base, values = None, {}
            if start is not None and i is not None:
                length = min(len(panel.dates) - start, horizon + 1)
                if tuple(panel.dates[start : start + length]) != tuple(window[:length]):
                    continue
                base, values, continuous = _local_returns(panel, i, start, length)
                # 只有日线库整体尚未更新到目标日时才补取，已确认的单股停牌不跨越。
                extend = continuous and length <= horizon
            # 缺少本地日历时，补指数前要与个股的日期再对齐一次。
            confirm_index = (
                5 in known and row.get("idx_t5_pct") is None and not confirmed.issuperset(window[:6])
            )
            needs_stock = any(n <= horizon and n not in values and n not in known for n in (1, 5, 20))
            if extend and (needs_stock or (confirm_index and window[0] in index and window[5] in index)):
                if remote is None:
                    try:
                        remote = _prices(stock.fetch_daily(symbol, bars=140), cutoff)
                    except Exception as exc:
                        log.warning("无法复盘 %s: %s", symbol, type(exc).__name__)
                        remote = {}
                ext_base, extra = _external_returns(remote, window)
                if ext_base:
                    base = base or ext_base
                    values = {**extra, **values}
            # 个股收益已经核验过时，基准可独立补齐。不得仅凭可能缺日的指数重定位已知结果。
            if confirm_index and 5 not in values:
                known.pop(5)
            values.update(known)
            if not values:
                continue
            base = row.get("base_close") or base
            idx5 = row.get("idx_t5_pct")
            if 5 in values and idx5 is None and window[0] in index and window[5] in index:
                idx5 = round(100 * (index[window[5]] / index[window[0]] - 1), 2)
            excess = round(values[5] - idx5, 2) if 5 in values and idx5 is not None else None
            result.append(
                {
                    "analysis_id": row["id"],
                    "symbol": symbol,
                    "decision": row["decision"],
                    "base_close": base,
                    "t1_pct": values.get(1),
                    "t5_pct": values.get(5),
                    "t20_pct": values.get(20),
                    "idx_t5_pct": idx5,
                    "excess_t5_pct": excess,
                }
            )
        return result

    if len(grouped) < 2:
        return [r for g in grouped.items() for r in calculate(g)]
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="review") as executor:
        return [row for group in executor.map(calculate, grouped.items()) for row in group]


def evaluate_analysis(row: dict) -> dict | None:
    return next(iter(_outcomes([dict(row)])), None)


def evaluate_pending() -> int:
    """仅写入可核验的新观察。外部故障或数据不完整，原记录和同期基准保持不变。"""
    with get_db() as db:
        rows = db.execute(
            """
            SELECT a.id,a.symbol,a.decision,a.price_at_decision,a.created_at,a.source,
                   o.base_close,o.t1_pct,o.t5_pct,o.t20_pct,o.idx_t5_pct
              FROM analyses a LEFT JOIN decision_outcomes o ON o.analysis_id=a.id
             WHERE a.created_at < ? AND a.price_at_decision > 0 AND a.decision IN ('buy','hold','avoid')
               AND (o.t20_pct IS NULL OR o.t5_pct IS NULL OR o.excess_t5_pct IS NULL OR o.t1_pct IS NULL
                    OR o.idx_t5_pct IS NULL)
        """,
            (today(),),
        ).fetchall()
    results = _outcomes([dict(row) for row in rows])
    if not results:
        return 0
    stamp = now()
    with get_db() as db:
        cursor = db.executemany(
            """
            INSERT INTO decision_outcomes
                (analysis_id,symbol,decision,base_close,t1_pct,t5_pct,t20_pct,idx_t5_pct,excess_t5_pct,updated_at)
            VALUES (:analysis_id,:symbol,:decision,:base_close,:t1_pct,:t5_pct,:t20_pct,
                    :idx_t5_pct,:excess_t5_pct,:updated_at)
            ON CONFLICT(analysis_id) DO UPDATE SET
                t1_pct=coalesce(t1_pct,excluded.t1_pct),
                t5_pct=coalesce(t5_pct,excluded.t5_pct),
                t20_pct=coalesce(t20_pct,excluded.t20_pct),
                idx_t5_pct=coalesce(idx_t5_pct,excluded.idx_t5_pct),
                excess_t5_pct=coalesce(round(coalesce(t5_pct,excluded.t5_pct)
                                         -coalesce(idx_t5_pct,excluded.idx_t5_pct),2),excess_t5_pct),
                updated_at=excluded.updated_at
            WHERE (t1_pct IS NULL AND excluded.t1_pct IS NOT NULL)
               OR (t5_pct IS NULL AND excluded.t5_pct IS NOT NULL)
               OR (t20_pct IS NULL AND excluded.t20_pct IS NOT NULL)
               OR (idx_t5_pct IS NULL AND excluded.idx_t5_pct IS NOT NULL)
               OR (excess_t5_pct IS NULL AND excluded.excess_t5_pct IS NOT NULL)
        """,
            ({**outcome, "updated_at": stamp} for outcome in results),
        )
        return cursor.rowcount


def review_rows(
    limit: int = 100, *, offset=0, q="", source="", version="", decision="", include_mock=True
) -> list[dict]:
    """只取表格需要的字段，不加载模型上下文。"""
    filters, params = [], []
    if q:
        filters.append("(instr(a.symbol,?) OR instr(lower(a.name),lower(?)))")
        params.extend((q, q))
    if not include_mock:
        filters.append("a.strategy_version != 'mock'")
    for field, value in (("source", source), ("strategy_version", version), ("decision", decision)):
        if value:
            filters.append(f"a.{field}=?")
            params.append(value)
    where = " WHERE " + " AND ".join(filters) if filters else ""
    with get_db() as db:
        rows = db.execute(
            f"""
            SELECT a.id,a.symbol,a.name,a.decision,a.confidence,a.summary,a.strategy_version,a.source,
                   a.created_at,a.price_at_decision,o.base_close,
                   o.t1_pct,o.t5_pct,o.t20_pct,o.idx_t5_pct,o.excess_t5_pct
              FROM analyses a LEFT JOIN decision_outcomes o ON o.analysis_id=a.id
              {where}
             ORDER BY a.created_at DESC,a.id DESC LIMIT ? OFFSET ?
        """,
            (*params, limit, offset),
        ).fetchall()
        return [dict(r) for r in rows]
