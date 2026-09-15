"""决策复盘：每条决策跟踪 T+1/5/20 真实涨跌幅，及相对沪深300 的超额收益。

判定基准：price_at_decision（决策时价格，接近决策日收盘）。
超额 = 个股 T+5 收益 - 沪深300 同窗口收益，衡量决策是否跑赢基准。
"""
import logging

import pandas as pd

from .. import cache
from ..datasource import kline, stock
from ..db import get_db, now, today

log = logging.getLogger(__name__)


def _index_hist() -> pd.DataFrame:
    return cache.cached("csi300_hist", 300, lambda: kline.fetch_kline("sh000300", bars=140, fq=""))


def _pct_at(after: pd.DataFrame, n: int, base: float | None) -> float | None:
    """决策后第 n 个交易日收盘相对基准的涨跌幅（%）。数据不足返回 None。"""
    if base is None or base <= 0 or len(after) < n:
        return None
    return round((float(after["close"].iloc[n - 1]) / base - 1) * 100, 2)


def evaluate_analysis(row: dict) -> dict | None:
    """单条决策的结果跟踪。返回 outcome 字段 dict。"""
    decision_date = row["created_at"][:10]
    base = row["price_at_decision"]
    try:
        hist = stock.fetch_daily(row["symbol"], bars=140)
    except Exception as e:
        log.warning("复盘取K线失败 %s: %s", row["symbol"], e)
        return None
    after = hist[hist["date"] > decision_date]

    t1 = _pct_at(after, 1, base)
    t5 = _pct_at(after, 5, base)
    t20 = _pct_at(after, 20, base)

    idx_t5 = None
    try:
        idx = _index_hist()
        idx_before = idx[idx["date"] <= decision_date]
        idx_after = idx[idx["date"] > decision_date]
        if len(idx_before) > 0:
            idx_t5 = _pct_at(idx_after, 5, float(idx_before["close"].iloc[-1]))
    except Exception as e:
        log.warning("复盘取沪深300失败: %s", e)

    excess = round(t5 - idx_t5, 2) if t5 is not None and idx_t5 is not None else None
    return {
        "analysis_id": row["id"],
        "symbol": row["symbol"],
        "decision": row["decision"],
        "base_close": base,
        "t1_pct": t1,
        "t5_pct": t5,
        "t20_pct": t20,
        "idx_t5_pct": idx_t5,
        "excess_t5_pct": excess,
    }


def evaluate_pending() -> int:
    """评估所有待跟踪决策（无记录或 t20 未满的）。返回处理条数。"""
    today_str = today()
    with get_db() as db:
        rows = db.execute(
            """SELECT a.* FROM analyses a
               LEFT JOIN decision_outcomes o ON o.analysis_id = a.id
               WHERE o.analysis_id IS NULL OR o.t20_pct IS NULL"""
        ).fetchall()
    count = 0
    for r in rows:
        row = dict(r)
        if row["created_at"][:10] >= today_str:
            continue  # 当日决策尚无 T+1
        outcome = evaluate_analysis(row)
        if outcome is None:
            continue
        with get_db() as db:
            db.execute(
                """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close,
                                                  t1_pct, t5_pct, t20_pct, idx_t5_pct, excess_t5_pct, updated_at)
                   VALUES (:analysis_id, :symbol, :decision, :base_close,
                           :t1_pct, :t5_pct, :t20_pct, :idx_t5_pct, :excess_t5_pct, :updated_at)
                   ON CONFLICT(analysis_id) DO UPDATE SET
                        t1_pct = :t1_pct, t5_pct = :t5_pct, t20_pct = :t20_pct,
                        idx_t5_pct = :idx_t5_pct, excess_t5_pct = :excess_t5_pct, updated_at = :updated_at""",
                {**outcome, "updated_at": now()},
            )
        count += 1
    return count


def review_rows(limit: int = 100) -> list[dict]:
    """决策 + 结果联表（复盘页）。source 供回填记录标注（DECISION-16，与实时分得清）。"""
    with get_db() as db:
        rows = db.execute(
            """SELECT a.id, a.symbol, a.name, a.decision, a.confidence, a.summary,
                      a.strategy_version, a.source, a.created_at,
                      o.base_close, o.t1_pct, o.t5_pct, o.t20_pct, o.idx_t5_pct, o.excess_t5_pct
               FROM analyses a LEFT JOIN decision_outcomes o ON o.analysis_id = a.id
               ORDER BY a.created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
