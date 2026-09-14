"""定时任务：盘中缓存刷新 + 收盘后全量分析/结算/复盘。"""
import logging
from datetime import datetime, time as dtime

from apscheduler.schedulers.background import BackgroundScheduler

from . import cache, jobs, trading_days
from .config import get_settings
from .db import dumps, get_db, set_setting, today

log = logging.getLogger(__name__)

# 收盘日循环的稳定任务名（DECISION-13）：定时 15:20 与手动「跑一轮」共用，同名互斥
# 堵根因六缺口#6（原先定时直调 run_daily_cycle 完全绕过任务互斥，可与手动并发双跑）。
DAILY_CYCLE_NAME = "收盘日循环"
# 日循环资源声明：逐只 LLM 分析占 llm 池；尾部 evaluate_pending 对全部 pending 逐条
# 拉 K 线（CB-3：K 线大户）+ 与抄底全市场扫描抢行情源（六缺口#5），故同时占 quote 池。
DAILY_CYCLE_RESOURCES = ("llm", "quote")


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


def warm_cache_job() -> None:
    """按 refresh_minutes 节奏预热自选股上下文缓存（DECISION-10）。

    ctx 缓存 TTL = refresh_minutes×60，本任务先到期先重建，用户常态命中热缓存，
    看板冷启动从十几秒降到秒级；走 _warm_async 同一单飞互斥入口（L2B-3：与启动预热/
    请求路径骨架兜底共用，任意时刻仅一个预热线程，不并发双拉行情源）。
    """
    from .web.routes import _warm_async

    _warm_async(None)


def run_daily_cycle() -> dict:
    """一轮完整收盘流程：全自选分析 → 决策处理 → 模拟盘结算 → 复盘评估。

    DECISION-12：逐只进度经 jobs.report 上报（第几只/当前谁/失败清单），前端任务条
    实时可见；不在任务线程中调用（直接调用/旧测试）时上报自动跳过。
    """
    from . import analyzer
    from .paper import engine
    from .review import evaluator

    with get_db() as db:
        rows = db.execute("SELECT symbol, name FROM watchlist").fetchall()
    names = {r["symbol"]: (r["name"] or r["symbol"]) for r in rows}
    symbols = list(names)
    results = {"analyzed": 0, "errors": 0, "symbols": len(symbols)}
    failures: list[dict] = []
    jobs.report(total=len(symbols), done=0, failed=0, current_label="", failures=failures)
    for symbol in symbols:
        label = names.get(symbol, symbol)
        jobs.report(current_label=label)
        # 同股互斥（L2C-1）：日循环逐只也登记，与批量/单股/精选/抄底评估双向防同股双跑；
        # 被占用的股记"跳过"人话原因，不中断整轮。
        if not jobs.try_acquire_symbol(symbol, "收盘日循环"):
            results["errors"] += 1
            failures.append({"symbol": symbol, "name": label,
                             "reason": f"该股正由「{jobs.symbol_owner(symbol)}」分析，本轮跳过"})
            jobs.report(done=results["analyzed"], failed=results["errors"], failures=failures)
            continue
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
            failures.append({"symbol": symbol, "name": label,
                             "reason": jobs.classify_error(str(e))})
        finally:
            jobs.release_symbol(symbol, "收盘日循环")
        jobs.report(done=results["analyzed"], failed=results["errors"], failures=failures)
    jobs.report(current_label="模拟盘结算与复盘评估")
    results.update(engine.settle())
    results["evaluated"] = evaluator.evaluate_pending()
    from . import intraday

    results["t1_evaluated"] = intraday.evaluate_events_t1()
    # DECISION-5：日循环完成即写心跳键 daily_cycle_at（看板"今日要点"展示用）。
    # 手动「跑一轮」与定时 15:20 共用本函数，写入天然统一。防半程设计：仅在整轮
    # 跑完后写入；中途异常（结算/评估抛错）则不写，看板如实显示"今日未跑"；
    # 逐只分析的失败已计入 errors 字段，仍算"完成（带失败）"。
    try:
        set_setting("daily_cycle_at", dumps({
            "date": today(),
            "time": datetime.now().strftime("%H:%M"),
            "analyzed": results["analyzed"],
            "errors": results["errors"],
            "symbols": results["symbols"],
            "settle_filled": results.get("filled", 0),
            "settle_closed": results.get("closed", 0),
            "settle_skipped": results.get("skipped", 0),
            "evaluated": results.get("evaluated", 0),
            "t1_evaluated": results.get("t1_evaluated", 0),
        }))
    except Exception:
        log.exception("daily_cycle_at 写入失败（日循环本身已完成）")
    log.info("日循环完成: %s", results)
    return results


def after_close_job() -> None:
    """交易日 15:20 收盘日循环（DECISION-13）：改经 jobs.submit 走统一任务入口。

    堵根因六缺口#6：原先直调 run_daily_cycle 完全绕过任务互斥，15:19 手动点的
    全量可与定时轮并发双跑（重复 analyses + 重复结算）。现在定时与手动共用稳定名
    DAILY_CYCLE_NAME 同名互斥（在跑则本轮跳过）；资源声明 llm+quote 与其他任务排队。
    """
    if not trading_days.is_trade_date(today()):
        return
    if jobs.submit(DAILY_CYCLE_NAME, run_daily_cycle, resources=DAILY_CYCLE_RESOURCES) is None:
        log.info("定时收盘日循环：同名任务已在进行（多半手动触发过），本轮跳过")


def intraday_plan_job() -> None:
    """交易日 09:25（集合竞价后）：为全部持仓股生成当日做T计划。"""
    if not trading_days.is_trade_date(today()):
        return
    from . import intraday

    with get_db() as db:
        rows = db.execute(
            "SELECT symbol FROM watchlist WHERE cost_price IS NOT NULL AND quantity IS NOT NULL"
        ).fetchall()
    for r in rows:
        try:
            plan = intraday.generate_plan(r["symbol"])
            if plan:
                log.info("做T计划 %s：低吸 %s / 高抛 %s / 止损 %s",
                         r["symbol"], plan["low"], plan["high"], plan["stop"])
        except Exception as e:
            log.exception("做T计划生成失败 %s: %s", r["symbol"], e)


def intraday_watch_job() -> None:
    """交易日 09:30–14:57 每 refresh_minutes：盯价一轮，穿越做T计划价位即触发事件。"""
    n = datetime.now()
    if n.weekday() >= 5 or not trading_days.is_trade_date(n.strftime("%Y-%m-%d")):
        return
    if not dtime(9, 30) <= n.time() <= dtime(14, 57):
        return
    from . import intraday

    try:
        intraday.watch_cycle()
    except Exception:
        log.exception("做T盯价一轮失败")


def intraday_expire_job() -> None:
    """交易日 15:05：当日做T计划标 expired，停止盯价。"""
    if not trading_days.is_trade_date(today()):
        return
    from . import intraday

    n = intraday.expire_plans()
    if n:
        log.info("做T计划已过期 %d 条", n)


def bottom_full_scan_job() -> None:
    """交易日 17:00：抄底观察名单全市场扫描（进池/流转/出池，约 3~6 分钟）。

    放在 15:20 日循环之后，避免与全自选 LLM 分析抢行情源与 LLM 配额。
    走 jobs.submit 与页面手动扫描同名互斥，防止 16:58 的手动扫描还在跑时并发再来一轮；
    声明 quote 池（DECISION-13：全清单逐只拉 K 线是行情大户，不占 LLM 池）。
    """
    if not trading_days.is_trade_date(today()):
        return
    from . import bottom

    def task():
        counts = bottom.full_scan()
        return f"定时全市场扫描完成：新入池 {counts['entered']}、状态流转 {counts['transitions']}、出池 {counts['exited']}"

    if jobs.submit("抄底全市场扫描", task, resources=("quote",)) is None:
        log.info("定时抄底全市场扫描：上一轮仍在进行，本轮跳过")


def start_scheduler() -> BackgroundScheduler | None:
    settings = get_settings()
    if not settings.scheduler_enabled:
        log.info("调度器未启用（SCHEDULER_ENABLED=false）")
        return None
    sched = BackgroundScheduler(timezone="Asia/Shanghai")
    sched.add_job(refresh_quotes, "interval", minutes=settings.refresh_minutes, id="refresh")
    sched.add_job(warm_cache_job, "interval", minutes=settings.refresh_minutes, id="warm")
    sched.add_job(after_close_job, "cron", day_of_week="mon-fri", hour=15, minute=20, id="daily_cycle")
    sched.add_job(intraday_plan_job, "cron", day_of_week="mon-fri", hour=9, minute=25, id="tplan")
    sched.add_job(intraday_watch_job, "interval", minutes=settings.refresh_minutes, id="twatch")
    sched.add_job(intraday_expire_job, "cron", day_of_week="mon-fri", hour=15, minute=5, id="texpire")
    sched.add_job(bottom_full_scan_job, "cron", day_of_week="mon-fri", hour=17, minute=0, id="bottom_full_scan")
    sched.start()
    log.info("调度器已启动：每 %d 分钟盘中刷新、做T盯价与自选股缓存预热，09:25 生成做T计划，15:05 计划过期，15:20 收盘流程，17:00 抄底全市场扫描",
             settings.refresh_minutes)
    return sched
