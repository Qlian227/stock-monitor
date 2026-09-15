"""一次性脚本：重置模拟盘账户现金（DECISION-1 / D2 定案 = 账户重置）。

背景：历史 mock 回填（strategy_version='mock'）的 7 笔平仓盈亏 +11,823 已混入
sim_account.cash，而真实策略 0 笔交易。按 D2 拍板把现金重置回 initial_capital；
mock 交易记录保留（「含测试数据」视图仍可查对账），KPI 从此只反映真实交易。

用法: uv run python scripts/reset_paper_account.py
幂等：现金已等于初始资金时提示 no-op，不做任何修改。
"""
import sys

from stock_monitor.db import get_db, now


def reset_account() -> dict:
    """把 sim_account.cash 重置回 initial_capital，返回执行摘要（可追溯/可测试）。"""
    with get_db() as db:
        row = db.execute("SELECT cash, initial_capital FROM sim_account WHERE name = 'default'").fetchone()
        if row is None:
            return {"ok": False, "reason": "sim_account 无记录（先启动一次服务完成初始化）"}
        before, capital = row["cash"], row["initial_capital"]
        # 护栏：真实策略已有平仓盈亏时重置会抹掉账目，拒绝执行（本脚本只为清除历史 mock 污染）
        real_closed = db.execute(
            "SELECT COUNT(*) AS n FROM sim_trades WHERE status = 'closed' AND strategy_version != 'mock'"
        ).fetchone()["n"]
        if real_closed:
            return {"ok": False,
                    "reason": f"发现 {real_closed} 笔真实策略平仓交易，重置会抹掉其盈亏，拒绝执行"}
        mock_trades = db.execute(
            "SELECT COUNT(*) AS n, SUM(pnl) AS s FROM sim_trades WHERE strategy_version = 'mock'"
        ).fetchone()
        noop = before == capital
        if not noop:
            db.execute("UPDATE sim_account SET cash = ?, updated_at = ? WHERE name = 'default'", (capital, now()))
        return {
            "ok": True, "noop": noop,
            "cash_before": before, "cash_after": capital if not noop else before,
            "initial_capital": capital,
            "mock_trades": mock_trades["n"] or 0, "mock_pnl": mock_trades["s"] or 0.0,
        }


if __name__ == "__main__":
    r = reset_account()
    if not r["ok"]:
        print(f"重置失败：{r['reason']}")
        sys.exit(1)
    print(f"模拟盘账户重置 —— {'无需重置（现金已等于初始资金）' if r['noop'] else '已完成'}")
    print(f"  现金：{r['cash_before']:,.2f} -> {r['cash_after']:,.2f}")
    print(f"  初始资金：{r['initial_capital']:,.2f}")
    print(f"  保留的 mock 测试交易：{r['mock_trades']} 笔（已实现盈亏 {r['mock_pnl']:,.2f}，"
          f"不进 KPI，仅「含测试数据」视图可见）")
