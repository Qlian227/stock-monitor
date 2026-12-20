"""按交易日跟踪决策。复用全市场收盘面板，单股缺历史时每轮每个代码只取一次。"""

import logging
import math
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .. import cache, styles
from ..db import dumps, loads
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
        values[n] = 100 * (ratio - 1)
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
            values[n] = 100 * (series[key] / base - 1)
    return base, values


def observe(path, window, index, horizons, saved=None):
    """对连续、同口径的收盘收益序列记录峰值和峰谷回撤。指数必须同起止日。"""
    out = {k: dict(v) for k, v in (saved or {}).items()}
    peak, drawdown = 1.0, 0.0
    for n in range(1, len(window)):
        if n not in path:
            break
        ratio = 1 + path[n] / 100
        peak = max(peak, ratio)
        drawdown = min(drawdown, ratio / peak - 1)
        if n in horizons:
            out.setdefault(str(n), {
                "start": window[0], "end": window[n], "pct": round(path[n], 2),
                "peak": round(100 * (peak - 1), 2), "drawdown": round(100 * drawdown, 2),
            })
    for item in out.values():
        start, end = item["start"], item["end"]
        if "index" not in item and start in index and end in index:
            item["index"] = round(100 * (index[end] / index[start] - 1), 2)
    return out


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
        windows = styles.spec(row.get("strategy_version", "v1")).windows or (1, 5, 20)
        grouped[row["symbol"]].append((row, dates[start : start + max(20, *windows) + 1], windows))

    def calculate(item):
        symbol, records = item
        i = indices.get(symbol)
        result, remote = [], None
        for row, window, windows in records:
            start = positions.get(window[0])
            target = sorted(set(windows).union((1, 5, 20)))
            horizon = max(n for n in target if n < len(window))
            saved = loads(row.get("windows")) or {}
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
            needs_stock = any(n <= horizon and n not in values and (
                (n in windows and n not in known and str(n) not in saved) or (n in (1, 5, 20) and n not in known)
            ) for n in target)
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
                    # 延长窗口须使用完整、连续的同一复权序列，不拼接两套路径。
                    if len(extra) > len(values):
                        values = extra
            # 个股收益已经核验过时，基准可独立补齐。不得仅凭可能缺日的指数重定位已知结果。
            if confirm_index and 5 not in values:
                known.pop(5)
            measured = observe(values, window, index, windows, saved)
            for n, original in known.items():
                if str(n) in measured and measured[str(n)]["pct"] != original:
                    measured.pop(str(n))  # 不把新序列的峰谷嫁接到口径不一致的旧收益
            values = {n: round(v, 2) for n, v in values.items() if n in (1, 5, 20)}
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
                    "windows": dumps(measured) if measured != saved else None,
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
            SELECT a.id,a.symbol,a.decision,a.price_at_decision,a.created_at,a.source,a.strategy_version,w.windows,
                   o.base_close,o.t1_pct,o.t5_pct,o.t20_pct,o.idx_t5_pct
              FROM analyses a LEFT JOIN decision_outcomes o ON o.analysis_id=a.id
              LEFT JOIN strategy_outcomes w ON w.analysis_id=a.id
             WHERE a.created_at < ? AND a.price_at_decision > 0 AND a.decision IN ('buy','hold','avoid')

        """,
            (today(),),
        ).fetchall()
    results = _outcomes([dict(row) for row in rows])
    if not results:
        return 0
    stamp = now()
    with get_db() as db:
        changed = 0
        sql = """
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
        """
        for outcome in results:
            values = {**outcome, "updated_at": stamp}
            existing = db.execute(sql, values).rowcount
            if outcome["windows"]:
                db.execute("""INSERT INTO strategy_outcomes (analysis_id, windows, updated_at)
                    VALUES (:analysis_id, :windows, :updated_at)
                    ON CONFLICT(analysis_id) DO UPDATE SET
                    windows=excluded.windows,updated_at=excluded.updated_at""", values)
            changed += bool(existing or outcome["windows"])
        return changed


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
                   a.created_at,a.price_at_decision,a.holding_period,o.base_close,w.windows,
                   CASE WHEN json_valid(a.snapshot) THEN json_extract(a.snapshot,'$.strategy_context.requested') END requested,
                   o.t1_pct,o.t5_pct,o.t20_pct,o.idx_t5_pct,o.excess_t5_pct
              FROM analyses a LEFT JOIN decision_outcomes o ON o.analysis_id=a.id
              LEFT JOIN strategy_outcomes w ON w.analysis_id=a.id
              {where}
             ORDER BY a.created_at DESC,a.id DESC LIMIT ? OFFSET ?
        """,
            (*params, limit, offset),
        ).fetchall()
        return [display_result(r) for r in rows]


def display_result(row):
    data = dict(row)
    n = styles.period(data["strategy_version"], data.get("holding_period"))
    window = (loads(data.pop("windows", None)) or {}).get(str(n), {})
    data.update(period=n, outcome=window.get("pct", data.get(f"t{n}_pct")))
    return data
