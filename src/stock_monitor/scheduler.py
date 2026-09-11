"""定时任务：盘中缓存刷新 + 收盘后全量分析/结算/复盘。"""
import logging
from datetime import datetime, time as dtime

from apscheduler.schedulers.background import BackgroundScheduler

from . import cache, trading_days
from .config import get_settings
from .db import get_db, today

log = logging.getLogger(__name__)


def is_trading_now() -> bool:
    n = datetime.now()
    if n.weekday() >= 5 or not trading_days.is_trade_date(n.strftime("%Y-%m-%d")):
        return False
    t = n.time()
    return dtime(9, 30) <= t <= dtime(11, 30) or dtime(13, 0) <= t <= dtime(15, 0)


def refresh_quotes() -> None:
    """盘中失效行情缓存，让看板下次拉新数据。"""
    if not is_trading_now():
        return
    cache.invalidate("ctx:")
    cache.invalidate("idx_spot:")
    log.info("盘中刷新：行情缓存已失效")


def run_daily_cycle() -> dict:
    """一轮完整收盘流程：全自选分析 → 决策处理 → 模拟盘结算 → 复盘评估。"""
    from . import analyzer
    from .paper import engine
    from .review import evaluator

    with get_db() as db:
        symbols = [r["symbol"] for r in db.execute("SELECT symbol FROM watchlist").fetchall()]
    results = {"analyzed": 0, "errors": 0, "symbols": len(symbols)}
    for symbol in symbols:
        try:
            record = analyzer.analyze(symbol)
            trade_id = engine.handle_decision(record)
            if trade_id:
                with get_db() as db:
                    db.execute("UPDATE analyses SET trade_id = ? WHERE id = ?", (trade_id, record["id"]))
            results["analyzed"] += 1
        except Exception as e:
            log.exception("日循环分析失败 %s: %s", symbol, e)
            results["errors"] += 1
    results.update(engine.settle())
    results["evaluated"] = evaluator.evaluate_pending()
    log.info("日循环完成: %s", results)
    return results


def after_close_job() -> None:
    if not trading_days.is_trade_date(today()):
        return
    run_daily_cycle()


def start_scheduler() -> BackgroundScheduler | None:
    settings = get_settings()
    if not settings.scheduler_enabled:
        log.info("调度器未启用（SCHEDULER_ENABLED=false）")
        return None
    sched = BackgroundScheduler(timezone="Asia/Shanghai")
    sched.add_job(refresh_quotes, "interval", minutes=settings.refresh_minutes, id="refresh")
    sched.add_job(after_close_job, "cron", day_of_week="mon-fri", hour=15, minute=20, id="daily_cycle")
    sched.start()
    log.info("调度器已启动：每 %d 分钟盘中刷新，交易日 15:20 收盘流程", settings.refresh_minutes)
    return sched
