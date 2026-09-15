"""复盘统计：命中率、平均收益、超额收益，按策略版本分组对比，支撑策略迭代。

DECISION-16/18 扩展：
- 错杀/踏空判定阈值常量（MISS_T5 等）定义在本模块，report.attribution_slices 与
  本周错误决策清单共用同一组数字（CB-8：防"迭代页切片算 8 条、复盘页说 12 条"的双口径）；
- weekly_compare（本周 vs 上周）/ weekly_errors（本周错误决策清单）/ version_compare
  （新旧版本并排对比，DECISION-17）供复盘页渲染。
"""
from datetime import datetime, timedelta

from ..db import get_db

# —— 错杀/踏空判定阈值（CB-6② 拍板数字，B3 归因切片与 B5 错误清单同一组） ——
MISS_T5 = 3.0         # avoid 错杀：被回避后 T+5 ≥ +3%（带涨幅门槛，t5=+0.1% 的回避是正确回避）
MISS_EXCESS = 1.5     # avoid 错杀：或超额 ≥ +1.5%（相对大盘也算踏空）
JUMP_T5 = 5.0         # hold 踏空：观望后 T+5 ≥ +5%
HOLD_LOSS_T5 = -5.0   # hold 拖延亏损侧：观望后 T+5 ≤ −5%（防"hold 一刀切改 buy"过拟合）

ERROR_KIND_LABEL = {
    "miss_avoid": "错杀回避",
    "jump_hold": "踏空观望",
    "loss_buy": "亏损买入",
}


def strategy_stats(include_mock: bool = False) -> list[dict]:
    """按策略版本聚合决策质量 + 模拟盘交易表现。

    命中定义：buy 决策在 T+5 上涨（t5_pct > 0）。
    默认剔除 mock 测试版本（DECISION-1），include_mock=True 保留测试视图。
    n_analyses 口径（B-9 统一）= 该版本全部决策数 = 买/观/避合计（此前错用
    decision_outcomes 条数，与同行"买/观/避"合计打架）；n_tracked 另列已跟踪 T+5 数。
    """
    with get_db() as db:
        cond = "" if include_mock else " WHERE strategy_version != 'mock'"
        versions = [r["strategy_version"] for r in db.execute(
            f"SELECT DISTINCT strategy_version FROM analyses{cond}"
        ).fetchall()]
        stats = []
        for v in versions:
            decisions = db.execute(
                "SELECT decision, t5_pct, t20_pct, excess_t5_pct FROM decision_outcomes "
                "WHERE analysis_id IN (SELECT id FROM analyses WHERE strategy_version = ?)", (v,)
            ).fetchall()
            trades = db.execute(
                """SELECT status, pnl, quantity, entry_price, exit_price FROM sim_trades
                   WHERE strategy_version = ?""", (v,)
            ).fetchall()

            buys = [d for d in decisions if d["decision"] == "buy" and d["t5_pct"] is not None]
            buy_hit = sum(1 for d in buys if d["t5_pct"] > 0)
            avg_buy_t5 = round(sum(d["t5_pct"] for d in buys) / len(buys), 2) if buys else None
            excesses = [d["excess_t5_pct"] for d in buys if d["excess_t5_pct"] is not None]
            avg_excess = round(sum(excesses) / len(excesses), 2) if excesses else None
            closed = [t for t in trades if t["status"] == "closed"]
            wins = [t for t in closed if (t["pnl"] or 0) > 0]
            total_pnl = round(sum(t["pnl"] or 0 for t in closed), 2)
            counts = {"buy": 0, "hold": 0, "avoid": 0}
            for d in db.execute(
                "SELECT decision, COUNT(*) AS n FROM analyses WHERE strategy_version = ? GROUP BY decision", (v,)
            ).fetchall():
                counts[d["decision"]] = d["n"]
            n_analyses = counts["buy"] + counts["hold"] + counts["avoid"]  # B-9：与买/观/避合计同源
            n_backfill = db.execute(
                "SELECT COUNT(*) AS n FROM analyses WHERE strategy_version = ? AND source = 'backfill'", (v,)
            ).fetchone()["n"]
            stats.append({
                "strategy_version": v,
                "n_analyses": n_analyses,
                "n_buy": counts["buy"], "n_hold": counts["hold"], "n_avoid": counts["avoid"],
                "n_tracked": len(decisions),                # 已跟踪 T+5 的决策数（含买/观/避）
                "n_backfill": n_backfill,                   # 回填记录数（DECISION-16 标注口径）
                "buy_with_t5": len(buys),
                "buy_hit_t5": buy_hit,
                "hit_rate_t5": round(buy_hit / len(buys) * 100, 1) if buys else None,
                "avg_buy_t5": avg_buy_t5,
                "avg_excess_t5": avg_excess,
                "n_trades": len(trades),
                "n_closed": len(closed),
                "n_win": len(wins),
                "trade_win_rate": round(len(wins) / len(closed) * 100, 1) if closed else None,
                "total_pnl": total_pnl,
            })
        return stats


def weekly_compare(today_str: str | None = None, include_mock: bool = False) -> dict:
    """本周 vs 上周决策质量对比（DECISION-18）：按 created_at 周窗口（周一~周日）分组。

    每周统计：决策数（该周全部决策，B-9 口径=买/观/避合计）、已跟踪 T+5 的 buy 数、
    buy 命中率（t5>0 占比）、buy 平均超额。刚产生的决策 T+5 未满不计入命中率分母。
    mock 剔除口径同 DECISION-1。
    """
    ref = datetime.strptime(today_str or datetime.now().strftime("%Y-%m-%d"), "%Y-%m-%d")
    monday = ref - timedelta(days=ref.weekday())  # 本周一

    def week_bounds(offset_weeks: int) -> tuple[str, str]:
        lo = monday + timedelta(weeks=offset_weeks)
        hi = lo + timedelta(weeks=1)
        return lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d")

    cond = "" if include_mock else " AND a.strategy_version != 'mock'"

    def week_stats(offset: int) -> dict:
        lo, hi = week_bounds(offset)
        with get_db() as db:
            row = db.execute(
                f"""SELECT COUNT(*) AS n,
                           SUM(a.decision = 'buy') AS n_buy,
                           SUM(a.decision = 'hold') AS n_hold,
                           SUM(a.decision = 'avoid') AS n_avoid
                    FROM analyses a WHERE substr(a.created_at, 1, 10) >= ? AND substr(a.created_at, 1, 10) < ?{cond}""",
                (lo, hi),
            ).fetchone()
            tr = db.execute(
                f"""SELECT COUNT(*) AS n, SUM(o.t5_pct > 0) AS hit, AVG(o.excess_t5_pct) AS avg_ex
                    FROM analyses a JOIN decision_outcomes o ON o.analysis_id = a.id
                    WHERE a.decision = 'buy' AND o.t5_pct IS NOT NULL
                      AND substr(a.created_at, 1, 10) >= ? AND substr(a.created_at, 1, 10) < ?{cond}""",
                (lo, hi),
            ).fetchone()
        n_buy_tracked = tr["n"] or 0
        return {
            "label": f"{lo} ~ {min(hi, ref.strftime('%Y-%m-%d'))}" if offset == 0 else f"{lo} ~ {hi}",
            "n": row["n"] or 0,
            "n_buy": row["n_buy"] or 0, "n_hold": row["n_hold"] or 0, "n_avoid": row["n_avoid"] or 0,
            "buy_with_t5": n_buy_tracked,
            "hit_rate": round((tr["hit"] or 0) / n_buy_tracked * 100, 1) if n_buy_tracked else None,
            "avg_excess": round(tr["avg_ex"], 2) if n_buy_tracked and tr["avg_ex"] is not None else None,
        }

    return {"this": week_stats(0), "prev": week_stats(-1)}


def weekly_errors(today_str: str | None = None, include_mock: bool = False,
                  limit: int = 20) -> list[dict]:
    """本周错误决策清单（DECISION-18）：错杀回避 / 踏空观望 / 亏损买入，带 T+5 实际数字。

    判定阈值与 B3 归因切片同一组常量（CB-8）：
    - 错杀回避：avoid 且 t5 ≥ MISS_T5 或超额 ≥ MISS_EXCESS；严重度 = t5（错过的涨幅）
    - 踏空观望：hold 且 t5 ≥ JUMP_T5；严重度 = t5（错过的涨幅）
    - 亏损买入：buy 且 t5 < 0；严重度 = −t5（亏损幅度）
    全表按严重度倒序（损失/错过最大的在最前）。回填记录带 backfill 标注（分得清）。
    """
    ref = datetime.strptime(today_str or datetime.now().strftime("%Y-%m-%d"), "%Y-%m-%d")
    lo = (ref - timedelta(days=ref.weekday())).strftime("%Y-%m-%d")
    cond = "" if include_mock else " AND a.strategy_version != 'mock'"
    with get_db() as db:
        rows = db.execute(
            f"""SELECT a.id, a.symbol, a.name, a.decision, a.confidence, a.strategy_version,
                       a.source, a.created_at, o.t5_pct, o.excess_t5_pct
                FROM analyses a JOIN decision_outcomes o ON o.analysis_id = a.id
                WHERE o.t5_pct IS NOT NULL AND substr(a.created_at, 1, 10) >= ?{cond}""",
            (lo,),
        ).fetchall()
    out = []
    for r in rows:
        t5, excess = r["t5_pct"], r["excess_t5_pct"]
        kind = None
        severity = None
        if r["decision"] == "avoid" and (t5 >= MISS_T5 or (excess is not None and excess >= MISS_EXCESS)):
            kind, severity = "miss_avoid", t5
        elif r["decision"] == "hold" and t5 >= JUMP_T5:
            kind, severity = "jump_hold", t5
        elif r["decision"] == "buy" and t5 < 0:
            kind, severity = "loss_buy", -t5
        if kind:
            out.append({**dict(r), "kind": kind, "kind_label": ERROR_KIND_LABEL[kind],
                        "severity": round(severity, 2)})
    out.sort(key=lambda x: x["severity"], reverse=True)
    return out[:limit]


def version_compare(include_mock: bool = False) -> list[dict]:
    """新旧版本并排对比数据（DECISION-17）：每版本一组全决策指标（CB-7④：试跑初期
    buy 可能为 0，默认指标采用全决策口径——错杀率/踏空率/置信度分桶平均 T+5），
    复盘页转置渲染成「指标 × 版本」并排卡。
    """
    cond = "" if include_mock else " AND strategy_version != 'mock'"
    with get_db() as db:
        versions = [r["strategy_version"] for r in db.execute(
            f"SELECT DISTINCT strategy_version FROM analyses WHERE 1=1{cond} ORDER BY strategy_version"
        ).fetchall()]
        out = []
        for v in versions:
            rows = db.execute(
                f"""SELECT a.decision, a.confidence, o.t5_pct, o.excess_t5_pct
                    FROM analyses a JOIN decision_outcomes o ON o.analysis_id = a.id
                    WHERE a.strategy_version = ? AND o.t5_pct IS NOT NULL""",
                (v,),
            ).fetchall()
            avoids = [r for r in rows if r["decision"] == "avoid"]
            holds = [r for r in rows if r["decision"] == "hold"]
            buys = [r for r in rows if r["decision"] == "buy"]
            buys_hit = sum(1 for r in buys if r["t5_pct"] > 0)
            excesses = [r["excess_t5_pct"] for r in buys if r["excess_t5_pct"] is not None]

            def miss_rate(items: list) -> float | None:
                if not items:
                    return None
                miss = sum(1 for r in items
                           if r["t5_pct"] >= MISS_T5 or (r["excess_t5_pct"] is not None
                                                         and r["excess_t5_pct"] >= MISS_EXCESS))
                return round(miss / len(items) * 100, 1)

            buckets = []
            for label, lo_b, hi_b in (("<0.5", None, 0.5), ("0.5~0.7", 0.5, 0.7), ("≥0.7", 0.7, None)):
                sel = [r["t5_pct"] for r in rows
                       if (lo_b is None or r["confidence"] >= lo_b) and (hi_b is None or r["confidence"] < hi_b)]
                buckets.append({
                    "label": label, "n": len(sel),
                    "avg_t5": round(sum(sel) / len(sel), 2) if sel else None,
                })
            full = [b["avg_t5"] for b in buckets if b["n"] > 0 and b["avg_t5"] is not None]
            monotonic = all(full[i] <= full[i + 1] for i in range(len(full) - 1)) if len(full) == 3 else None
            trades = db.execute(
                "SELECT status, pnl FROM sim_trades WHERE strategy_version = ?", (v,)
            ).fetchall()
            closed = [t for t in trades if t["status"] == "closed"]
            wins = [t for t in closed if (t["pnl"] or 0) > 0]
            out.append({
                "version": v,
                "tracked": len(rows),
                "miss_rate": miss_rate(avoids),
                "miss_n": len(avoids),
                "jump_rate": (round(sum(1 for r in holds if r["t5_pct"] >= JUMP_T5) / len(holds) * 100, 1)
                              if holds else None),
                "jump_n": len(holds),
                "hold_loss_rate": (round(sum(1 for r in holds if r["t5_pct"] <= HOLD_LOSS_T5) / len(holds) * 100, 1)
                                   if holds else None),
                "conf_buckets": buckets,
                "conf_monotonic": monotonic,
                "buy_hit_rate": round(buys_hit / len(buys) * 100, 1) if buys else None,
                "buy_n": len(buys),
                "avg_excess": round(sum(excesses) / len(excesses), 2) if excesses else None,
                "trade_win_rate": round(len(wins) / len(closed) * 100, 1) if closed else None,
            })
        return out
