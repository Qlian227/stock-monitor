"""复盘统计：命中率、平均收益、超额收益，按策略版本分组对比，支撑策略迭代。"""
from ..db import get_db


def strategy_stats(include_mock: bool = False) -> list[dict]:
    """按策略版本聚合决策质量 + 模拟盘交易表现。

    命中定义：buy 决策在 T+5 上涨（t5_pct > 0）。
    默认剔除 mock 测试版本（DECISION-1），include_mock=True 保留测试视图。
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
            stats.append({
                "strategy_version": v,
                "n_analyses": len(decisions),
                "n_buy": counts["buy"], "n_hold": counts["hold"], "n_avoid": counts["avoid"],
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
