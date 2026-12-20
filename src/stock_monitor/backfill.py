"""本地历史验证。决策以 D 日收盘为准，保留随后完整的 20 个交易日供复盘。

python -m stock_monitor.backfill --symbols 600519,000858 --days 10 --mock
去掉 --mock 会调用模型，每个股票、版本、交易日最多发起一次决策。
"""
import argparse
import fcntl
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import analyzer, styles
from .config import get_settings
from .datasource import history, kline
from .datasource.market import CHINA_INDICES, TC_INDEX_SYMBOLS
from .datasource.stock import normalize_symbol
from .db import dumps, get_db, init_db
from .indicators import indicators_snapshot
from .review import evaluator

log = logging.getLogger(__name__)

MAX_DAYS = 20
# 15:15 不能使用当日尚未收盘的海外指数，历史快照只纳入有当日记录的沪深指数。
BACKFILL_INDICES = tuple(CHINA_INDICES)
_PRICES = ["open", "high", "low", "close"]


def _index_asof_cache(names, bars=140):
    def load(name):
        try:
            return kline.fetch_kline(TC_INDEX_SYMBOLS[name], bars=bars, fq="")
        except Exception as exc:
            log.warning("回填取指数日线失败 %s: %s", name, exc)
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        return {n: df for n, df in zip(names, pool.map(load, names)) if df is not None}


def _index_asof(name, hist, day):
    if hist is None:
        return None
    sub = hist[hist["date"] <= day].tail(6)
    if len(sub) < 6 or sub.iloc[-1]["date"] != day:
        return None
    prices = sub["close"].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or min(prices) <= 0:
        return None
    last, prev, p5 = map(float, (prices[-1], prices[-2], prices[0]))
    return {"name": name, "date": day, "price": last, "change": round(last - prev, 2),
            "pct_change": round((last / prev - 1) * 100, 2),
            "pct_change_5d": round((last / p5 - 1) * 100, 2)}


def fetch_daily(symbol, bars):
    """无本地面板时取未复权行情。不能使用以今天为锚点的前复权价格。"""
    code, prefix = normalize_symbol(symbol)
    return kline.fetch_kline(prefix + code, bars=bars, fq="")


def _stock_days(symbol, panel, calendar, days):
    # 时间轴来自已收盘的全市场交易日，不随单股在 D 日以后的停复牌变化。
    if (panel and symbol in panel.symbols and panel.dates[0] <= calendar[-days-25]
            and panel.dates[-1] >= calendar[-1]):
        i = panel.symbols.index(symbol)
        frame = pd.DataFrame({"date": panel.dates, **{
            field: getattr(panel, field)[i] for field in (*_PRICES, "volume", "previous")}})
    else:
        frame = fetch_daily(symbol, bars=180)
    return frame.set_index("date").reindex(calendar).rename_axis("date").reset_index()


def backfill_snapshot(symbol: str, df: pd.DataFrame, date: str, index_hist: dict) -> dict:
    """只使用截至 D 的连续日线。复权锚定 D，保留 D 日原价与当时参考昨收。"""
    sub = df[df["date"] <= date].copy()
    cols = [*_PRICES, "volume"]
    if "previous" in sub:
        cols.append("previous")
    values = sub[cols].to_numpy(dtype=float)
    invalid = np.flatnonzero(~np.isfinite(values).all(axis=1) | (values <= 0).any(axis=1))
    if len(invalid):
        sub = sub.iloc[invalid[-1]+1:].copy()
    if len(sub) < 26 or sub.iloc[-1]["date"] != date:
        raise ValueError(f"{symbol} 在 {date} 缺当日收盘或连续日线不足 26 根")
    basis = "未复权日线，涨跌按相邻收盘计算"
    if "previous" in sub:
        # 与本地复盘的逐日 close / previous 连乘同口径，不能让 D 后除权改变决策价。
        prices = sub[_PRICES].to_numpy(dtype=float, copy=True)
        links = sub["previous"].to_numpy(dtype=float)[1:] / prices[:-1, 3]
        prices[:-1] *= np.cumprod(links[::-1])[::-1, None]
        sub[_PRICES] = np.round(prices, 10)
        basis = "以决策日为锚，按每日参考昨收衔接"
    indicators = indicators_snapshot(sub)
    if not indicators:
        raise ValueError(f"{symbol} 在 {date} 指标不可用")
    bar, prev = sub.iloc[-1], float(sub.iloc[-2]["close"])
    spot = {"code": symbol, "name": symbol, "date": date, "price_basis": basis,
            "price": float(bar["close"]), "prev_close": prev, "pct_change": indicators["pct_change_1d"],
            "change": round(float(bar["close"]) - prev, 4),
            **{field: float(bar[field]) for field in ("open", "high", "low", "volume")}}
    china = [item for n in BACKFILL_INDICES if (item := _index_asof(n, index_hist.get(n), date))]
    return {"as_of": date, "stock": {"symbol": symbol, "name": symbol, "spot": spot, "indicators": indicators},
            "market": {"china": china, "overseas": [], "usdcny": None}, "pulse": None}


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
        "suggested_position": None,
        "holding_period": None,
        "invalidation": "[mock] 无",
        "industry": "",
        "snapshot": snapshot,
    }


def run(symbols: list[str], days: int, use_mock: bool, version: str) -> dict:
    summary = run_decisions(symbols, days, version, use_mock=use_mock)
    summary["evaluated"] = evaluator.evaluate_pending()
    return summary


def run_decisions(symbols: list[str], days: int, version: str, progress=None, *, use_mock=False) -> dict:
    """网页和命令行共用天数、去重和并发限制，不在模型请求期间持有 SQLite 写锁。"""
    if type(days) is not int or not 1 <= days <= MAX_DAYS:
        raise ValueError(f"回填天数须在 1 至 {MAX_DAYS} 之间")
    codes = list(dict.fromkeys(normalize_symbol(s)[0] for s in symbols))
    if not codes:
        raise ValueError("请指定股票代码")
    if not use_mock and version not in analyzer.choices():
        raise ValueError("策略版本不存在")
    init_db()
    if not use_mock and not analyzer.llm_config()["api_key"]:
        raise analyzer.LLMError("未配置 LLM API Key，未执行历史回填")
    # 单机的网页和 CLI 可能在不同进程。文件锁随进程退出自动释放，不依赖超时清理。
    lock = Path(get_settings().db_path).resolve().with_suffix(".backfill.lock")
    with lock.open("a") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("同一数据库已有历史回填任务运行，请等待完成") from exc
        return _run(codes, days, "mock" if use_mock else version, progress)


def _run(symbols, days, version, progress):
    try:
        panel = history.panel()
    except (history.HistoryUnavailable, OSError):
        panel = None
    index_hist = _index_asof_cache(BACKFILL_INDICES)
    observed = set(history.closed_days())
    if panel:
        observed.update(panel.dates)
    for name in BACKFILL_INDICES:
        if name in index_hist:
            observed.update(index_hist[name]["date"])
    cutoff = history.cutoff()
    dates = sorted(day for day in observed if day <= cutoff)
    if len(dates) < days + 20 + 25:
        raise ValueError("可核验的交易日不足，请先同步沪深收盘日线")
    calendar = dates[-180:-20]
    decision_days = calendar[-days:]
    # D-1、D-5 必须按同一交易日历定位，指数缺行不能拿更早的收盘补位。
    index_hist = {name: frame.set_index("date").reindex(calendar).rename_axis("date").reset_index()
                  for name, frame in index_hist.items() if name in BACKFILL_INDICES}
    summary = {"decisions": 0, "errors": 0, "skipped": 0, "symbols": len(symbols)}
    failures = []

    def report():
        if progress:
            progress(total=len(symbols)*days, done=summary["decisions"], skipped=summary["skipped"],
                     failed=summary["errors"], failures=failures)

    report()
    for symbol in symbols:
        with get_db() as db:
            stored = list(db.execute(
                f"""SELECT substr(created_at,1,10),strategy_version,{styles.REQUEST_SQL}
                FROM analyses WHERE symbol=? AND created_at>=?""", (symbol, decision_days[0])))
            existing = {day for day, actual, mode in stored if version in (actual, mode)}
            completed = {(day, actual) for day, actual, _ in stored}
            name = db.execute("SELECT name FROM watchlist WHERE symbol=?", (symbol,)).fetchone()
        label = name[0] if name and name[0] else symbol
        todo = [day for day in decision_days if day not in existing]
        summary["skipped"] += days - len(todo)
        if not todo:
            report()
            continue
        try:
            frame = _stock_days(symbol, panel, calendar, days)
        except Exception as exc:
            log.warning("回填准备失败 %s: %s", symbol, exc)
            failures.append({"symbol":symbol, "name":label, "reason":"获取历史行情失败"})
            summary["errors"] += len(todo)
            report()
            continue
        for day in todo:
            try:
                snapshot = backfill_snapshot(symbol, frame, day, index_hist)
                if version == "auto":
                    actual = styles.classify(snapshot["stock"], version, day)["selected"]
                    if (day, actual) in completed:
                        summary["skipped"] += 1
                        report()
                        continue
                record = mock_decide(snapshot) if version == "mock" else analyzer.analyze_snapshot(snapshot, version)
                # 当前名称只用于界面，不把今天的改名、风险警示和真实持仓提供给历史模型。
                with get_db() as db:
                    db.execute(
                        """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                                 price_at_decision, strategy_version, snapshot,
                                                 suggested_position, holding_period, invalidation,
                                                 holder_action, entry_trigger, source, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'backfill', ?)""",
                        (symbol, label, record["decision"], record["confidence"], dumps(record["reasons"]),
                         dumps(record["risks"]), record["summary"], record["price_at_decision"], record["strategy_version"],
                         dumps(record["snapshot"]), record["suggested_position"], record["holding_period"],
                         record["invalidation"], "", record.get("entry_trigger") or "", f"{day} 15:15:00"))
                summary["decisions"] += 1
            except analyzer.LLMServiceError:
                # 单日证据不足只跳过该日。鉴权、配额或服务故障会影响整批，停止继续付费。
                raise
            except Exception as exc:
                log.warning("回填决策失败 %s@%s: %s", symbol, day, exc)
                failures.append({"symbol":symbol, "name":label, "reason":f"{day} 模型或日线数据不可用"})
                summary["errors"] += 1
            report()
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="历史回填验证全链路")
    ap.add_argument("--symbols", default="600519", help="逗号分隔的股票代码")
    ap.add_argument("--days", type=int, default=10, choices=range(1, MAX_DAYS + 1), help="回填决策天数（交易日）")
    ap.add_argument("--mock", action="store_true", help="用规则决策替代 LLM（仅验证链路，不耗token）")
    ap.add_argument("--version", default="auto", help="策略版本")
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
        )


if __name__ == "__main__":
    main()
