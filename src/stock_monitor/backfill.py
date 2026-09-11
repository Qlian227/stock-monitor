"""历史回填验证：用过去真实历史行情跑通 决策→模拟盘→复盘 全链路。

用法:
  uv run python -m stock_monitor.backfill --symbols 600519,000858 --days 10           # 真实 LLM
  uv run python -m stock_monitor.backfill --symbols 600519 --days 10 --mock           # 规则决策验证链路

- 每个回填日 D 只用 ≤D 的数据组装快照（个股K线切片 + 大盘/恒指历史K线；
  板块当日表现/资金流/新闻/汇率为当日接口，无法回溯，标注缺失由 prompt 忽略）
- buy 决策以 D+1 开盘价成交（引擎规则不变），逐日结算
- 决策落库 created_at = D 日 15:15；结束后自动跑复盘评估
成本提示: 真实 LLM 模式调用次数 = 股票数 × days
"""
import argparse
import logging

import pandas as pd

from . import analyzer
from .datasource import kline
from .datasource.market import TC_INDEX_SYMBOLS, _match_board
from .datasource.stock import fetch_daily
from .db import dumps, get_db, init_db, loads
from .indicators import indicators_snapshot
from .paper import engine
from .review import evaluator

log = logging.getLogger(__name__)

# 回填可用历史K线的指数（美股指数腾讯只回最新一根，回填时标注缺失）
BACKFILL_INDICES = ["上证指数", "深证成指", "创业板指", "沪深300", "恒生指数"]


def _index_asof_cache(names: list[str], bars: int = 140) -> dict[str, pd.DataFrame]:
    out = {}
    for n in names:
        try:
            out[n] = kline.fetch_kline(TC_INDEX_SYMBOLS[n], bars=bars, fq="")
        except Exception as e:
            log.warning("回填取指数K线失败 %s: %s", n, e)
    return out


def _index_asof(name: str, hist: pd.DataFrame | None, date: str) -> dict | None:
    if hist is None:
        return None
    sub = hist[hist["date"] <= date]
    if len(sub) < 6:
        return None
    last, prev, p5 = sub.iloc[-1], sub.iloc[-2], sub.iloc[-6]
    return {
        "name": name,
        "price": float(last["close"]),
        "pct_change": round((float(last["close"]) / float(prev["close"]) - 1) * 100, 2),
        "change": round(float(last["close"]) - float(prev["close"]), 2),
        "pct_change_5d": round((float(last["close"]) / float(p5["close"]) - 1) * 100, 2),
    }


def backfill_snapshot(symbol: str, df: pd.DataFrame, date: str, index_hist: dict, name: str) -> dict:
    """组装 D 日时点快照：只使用 ≤D 的数据。"""
    sub = df[df["date"] <= date]
    if len(sub) < 26:
        raise ValueError(f"{symbol} 在 {date} 前数据不足")
    bar, prev = sub.iloc[-1], sub.iloc[-2]

    stock_ctx = {
        "symbol": symbol,
        "name": name,
        "spot": {
            "code": symbol, "name": name,
            "price": float(bar["close"]),
            "pct_change": round((float(bar["close"]) / float(prev["close"]) - 1) * 100, 2),
            "change": round(float(bar["close"]) - float(prev["close"]), 2),
            "open": float(bar["open"]), "high": float(bar["high"]), "low": float(bar["low"]),
            "prev_close": float(prev["close"]),
            "volume": float(bar["volume"]), "amount": None,
        },
        "indicators": indicators_snapshot(sub),
        "industry": None, "concepts": [], "board_today": None,
        "fund_flow": None,   # 资金流接口只有当日数据，无法回溯
        "news": None,        # 新闻同理
    }
    market_ctx = {
        "china": [x for x in (_index_asof(n, index_hist.get(n), date) for n in BACKFILL_INDICES if n != "恒生指数") if x],
        "overseas": [x] if (x := _index_asof("恒生指数", index_hist.get("恒生指数"), date)) else [],
        "usdcny": None,
    }
    return {
        "stock": stock_ctx,
        "market": market_ctx,
        "pulse": None,   # 市场脉动证据为当日接口，无法回溯，标注缺失由 prompt 忽略
    }


def mock_decide(snapshot: dict) -> dict:
    """规则决策（仅用于链路验证，不调 LLM）：金叉买、死叉避、其余观望。"""
    ind = snapshot["stock"]["indicators"]
    cross = ind["macd_cross"] if ind else None
    decision = {"golden": "buy", "dead": "avoid"}.get(cross, "hold")
    reasons = []
    if cross == "golden":
        reasons.append(f"[mock] MACD金叉 DIF {ind['macd_dif']} 上穿 DEA {ind['macd_dea']}")
    if ind and ind["ma_bullish"]:
        reasons.append("[mock] 均线多头排列")
    return {
        "symbol": snapshot["stock"]["symbol"],
        "name": snapshot["stock"]["name"],
        "decision": decision,
        "confidence": 0.5,
        "reasons": reasons or ["[mock] 无明显信号"],
        "risks": [],
        "summary": "[mock] 规则决策：链路验证用",
        "price_at_decision": snapshot["stock"]["spot"]["price"],
        "strategy_version": "mock",
        "suggested_position": 1.0,
        "holding_period": "mid",
        "invalidation": "[mock] 无",
        "industry": "",
        "snapshot": snapshot,
    }


def run(symbols: list[str], days: int, use_mock: bool, version: str) -> dict:
    from .datasource.stock import fetch_name

    init_db()
    summary = {"decisions": 0, "errors": 0}
    # 指数历史K线全量拉一次复用
    index_hist = _index_asof_cache(BACKFILL_INDICES)

    for symbol in symbols:
        try:
            df = fetch_daily(symbol, bars=180)
            all_dates = df["date"].tolist()
            # 决策日窗口：留出 21 根K线保证 T+20 可评估
            decision_days = all_dates[-(days + 21):-21]
            name = fetch_name(symbol)
        except Exception as e:
            log.error("回填准备失败 %s: %s", symbol, e)
            summary["errors"] += 1
            continue

        for d in decision_days:
            try:
                snapshot = backfill_snapshot(symbol, df, d, index_hist, name)
                if use_mock:
                    record = mock_decide(snapshot)
                else:
                    record = analyzer.analyze_snapshot(snapshot, version)
                with get_db() as db:
                    cur = db.execute(
                        """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                                 price_at_decision, strategy_version, snapshot,
                                                 suggested_position, holding_period, invalidation,
                                                 holder_action, entry_trigger, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (record["symbol"], record["name"], record["decision"], record["confidence"],
                         dumps(record["reasons"]), dumps(record["risks"]), record["summary"],
                         record["price_at_decision"], record["strategy_version"], dumps(record["snapshot"]),
                         record["suggested_position"], record["holding_period"], record["invalidation"],
                         record.get("holder_action") or "", record.get("entry_trigger") or "",
                         f"{d} 15:15:00"),
                    )
                    record["id"] = cur.lastrowid
                trade_id = engine.handle_decision(record, decision_time=f"{d} 15:15:00")
                if trade_id:
                    with get_db() as db:
                        db.execute("UPDATE analyses SET trade_id = ? WHERE id = ?", (trade_id, record["id"]))
                summary["decisions"] += 1
            except Exception as e:
                log.exception("回填决策失败 %s@%s: %s", symbol, d, e)
                summary["errors"] += 1

        # 逐日结算该股决策窗口之后的全部交易日
        last = all_dates[-1]
        settle_days = [x for x in all_dates if x > decision_days[0]]
        for d in settle_days:
            engine.settle(date=d)

    evaluated = evaluator.evaluate_pending()
    summary["evaluated"] = evaluated
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="历史回填验证全链路")
    ap.add_argument("--symbols", default="600519", help="逗号分隔的股票代码")
    ap.add_argument("--days", type=int, default=10, help="回填决策天数（交易日）")
    ap.add_argument("--mock", action="store_true", help="用规则决策替代 LLM（仅验证链路，不耗token）")
    ap.add_argument("--version", default="v1", help="策略版本")
    args = ap.parse_args()

    from .review.stats import strategy_stats

    result = run(args.symbols.split(","), args.days, args.mock, args.version)
    print(f"\n回填完成: {result}")
    print("复盘结果:")
    for row in evaluator.review_rows(30):
        print(
            f"  {row['created_at'][:10]} {row['symbol']} {row['name']} "
            f"{row['decision']:5s} T+1={row['t1_pct']} T+5={row['t5_pct']} "
            f"超额={row['excess_t5_pct']}"
        )
    for s in strategy_stats():
        print(
            f"  [{s['strategy_version']}] 决策{s['n_analyses']}笔 buy T+5命中"
            f"{s['buy_hit_t5']}/{s['buy_with_t5']} 命中率{s['hit_rate_t5']}% "
            f"平仓{s['n_closed']}笔 胜率{s['trade_win_rate']}% 盈亏{s['total_pnl']}"
        )


if __name__ == "__main__":
    main()
