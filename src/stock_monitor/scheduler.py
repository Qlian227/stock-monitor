"""定时任务：盘中缓存刷新 + 收盘后全量分析与复盘。"""
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, time as dtime
from functools import partial

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.schedulers.base import STATE_RUNNING

from . import cache, jobs, trading_days, styles
from .config import get_settings
from .db import dumps, get_db, get_setting, loads, set_setting, today

log = logging.getLogger(__name__)

# 收盘日循环的稳定任务名（DECISION-13）：定时 15:20 与手动「跑一轮」共用，同名互斥
# 堵根因六缺口#6（原先定时直调 run_daily_cycle 完全绕过任务互斥，可与手动并发双跑）。
DAILY_CYCLE_NAME = "收盘日循环"
# 收盘分析占用模型配额，复盘可能按代码补充本地缺失的行情。
DAILY_CYCLE_RESOURCES = ("llm", "quote")
# 补跑时间窗（DECISION-14）：now ≥ 15:20 且今日日循环缺失（daily_cycle_at 非今日）时，
# 服务启动即后台补跑；历史断档不回补（只管今天——CB-4⑤）。
CATCHUP_AFTER = dtime(15, 20)
# 行级幂等（DECISION-14/CB-4④）的版本口径：当日「同版本已分析」则跳过。默认版跟随
# analyzer.default_version()（settings 键 default_strategy_version，人工切换——DECISION-17
# 联动：批次四前此处为硬编码 "v1"，现改动态读取，切换后日循环/幂等口径自动跟随）；
# bottom/精选等其它版本不算（口径互不污染——根因 §4.1：按"当日有无 v1 记录"判断
# 不可靠的教训即版本口径）。_DEFAULT_VERSION 常量保留为回退值，仅在读取失败时使用。
_DEFAULT_VERSION = "auto"


def _current_default_version() -> str:
    """当前默认策略版本（DECISION-17）：analyzer.default_version() 动态读取；
    读取失败回退自动匹配（宁可多分析一次，不静默跳过当日全部自选）。"""
    try:
        from .analyzer import default_version

        return default_version()
    except Exception as e:
        log.warning("读取默认策略版本失败（回退 %s）: %s", _DEFAULT_VERSION, e)
        return _DEFAULT_VERSION


def _analyzed_today(symbol: str) -> bool:
    """当日同版本（默认版本，人工可切换）已有分析记录（DECISION-14 行级幂等，手动分析算）。

    DB 已有同日重复实证（根因 §4.1：002747 同日两条 v1）——手动/批量分析过的股票，
    日循环/补跑不再重复落库。复盘评估 不受影响照常全跑（CB-4④：幂等且必须全跑）。
    """
    version = _current_default_version()
    with get_db() as db:
        row = db.execute(
            f"""SELECT 1 FROM analyses
               WHERE symbol = ? AND {styles.entry_sql(version)} = ? AND source = 'live' AND substr(created_at, 1, 10) = ?
               LIMIT 1""",
            (symbol, version, today()),
        ).fetchone()
    return row is not None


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


def monitor_tick() -> None:
    """无需打开浏览器。与监控页面共用批量行情与触发状态。"""
    from . import monitor, quotes

    if monitor.in_window() and monitor.has_rules() and trading_days.is_trade_date(today()):
        with get_db() as db:
            symbols = [r["symbol"] for r in db.execute("SELECT symbol FROM watchlist ORDER BY symbol")]
        if symbols:
            quotes.snapshot(symbols)


def warm_cache_job() -> None:
    """按 refresh_minutes 节奏预热自选股上下文缓存（DECISION-10）。

    ctx 缓存 TTL = refresh_minutes×60，本任务先到期先重建，用户常态命中热缓存，
    看板冷启动从十几秒降到秒级；走 _warm_async 同一单飞互斥入口（L2B-3：与启动预热/
    请求路径骨架兜底共用，任意时刻仅一个预热线程，不并发双拉行情源）。
    """
    from .web.routes import _warm_async

    _warm_async(None)


def _evaluate():
    """仅更新复盘指标。模型分析由收盘日循环独立执行。"""
    from . import alerts, intraday
    from .review import evaluator

    result = {"evaluated":evaluator.evaluate_pending(), "t1_evaluated":intraday.evaluate_events_t1()}
    try:
        result["anomalies"] = alerts.run_anomaly_checks()
    except Exception:
        log.exception("异常信号检查失败")
        result["anomalies"] = []
    return result


def submit_review() -> bool:
    def task():
        result = _evaluate()
        return (f"新增或补齐 {result['evaluated']} 条决策、{result['t1_evaluated']} 条做T事件，"
                f"发现 {len(result['anomalies'])} 条异常信号")

    return jobs.submit("复盘评估", task, resources=("quote",)) is not None


def review_after_sync():
    """日线在 16:00 后确认。17:00 的本地同步后补齐今天到期的数据。"""
    if trading_days.is_trade_date(today()):
        submit_review()


def run_daily_cycle(trigger: str = "manual") -> dict:
    """一轮完整收盘流程：全自选分析 → 复盘评估。

    DECISION-12：逐只进度经 jobs.report 上报（第几只/当前谁/失败清单），前端任务条
    实时可见；不在任务线程中调用（直接调用/旧测试）时上报自动跳过。
    trigger（DECISION-14）：触发方式 scheduled（15:20 定时）/ manual（手动「跑一轮」）
    / catchup（启动补跑），写入 daily_cycle_at 供看板「补跑」标记展示。

    行级幂等（DECISION-14/CB-4④）：逐只分析前查当日同版本已分析则跳过（计入进度
    「跳过 N」），手动分析过的股票不再重复落库；评估不受跳过影响照常全跑。
    """
    from . import analyzer

    with get_db() as db:
        rows = db.execute("SELECT symbol, name FROM watchlist").fetchall()
    names = {r["symbol"]: (r["name"] or r["symbol"]) for r in rows}
    symbols = list(names)
    results = {"analyzed": 0, "errors": 0, "skipped_today": 0, "symbols": len(symbols)}
    failures: list[dict] = []
    jobs.report(total=len(symbols), done=0, failed=0, skipped=0, current_label="", failures=failures)
    for symbol in symbols:
        label = names.get(symbol, symbol)
        jobs.report(current_label=label)
        # 行级幂等（DECISION-14）：当日同版本已分析（手动/批量分析算）则跳过，不抢锁
        # 不重复落库；跳过计入进度 skipped，失败清单不记（不是失败）。
        if _analyzed_today(symbol):
            results["skipped_today"] += 1
            jobs.report(done=results["analyzed"], failed=results["errors"],
                        skipped=results["skipped_today"], failures=failures)
            continue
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
            if isinstance(record, dict) and record.get("decision") == "pending":
                # 已有实时资料，次轮仍按原来的同日同策略幂等规则跳过。
                results["partial"] = results.get("partial", 0) + 1
                jobs.report(partial=results["partial"])
            else:
                results["analyzed"] += 1
        except Exception as e:
            log.exception("日循环分析失败 %s: %s", symbol, e)
            results["errors"] += 1
            failures.append({"symbol": symbol, "name": label,
                             "reason": jobs.classify_error(str(e))})
        finally:
            jobs.release_symbol(symbol, "收盘日循环")
        jobs.report(done=results["analyzed"], failed=results["errors"], failures=failures)
    jobs.report(current_label="复盘评估")
    results.update(_evaluate())
    # DECISION-5：日循环完成即写心跳键 daily_cycle_at（看板"今日要点"展示用）。
    # 手动「跑一轮」与定时 15:20 共用本函数，写入天然统一。防半程设计：仅在整轮
    # 跑完后写入；中途异常（评估抛错）则不写，看板如实显示"今日未跑"；
    # 逐只分析的失败已计入 errors 字段，仍算"完成（带失败）"。
    # DECISION-14：新增 trigger（scheduled/manual/catchup）与 skipped（行级幂等跳过数），
    # 看板日循环行据此显示「今日 HH:MM 补跑：分析 N 只（跳过 X · 失败 M）」。
    try:
        set_setting("daily_cycle_at", dumps({
            "date": today(),
            "time": datetime.now().strftime("%H:%M"),
            "trigger": trigger,
            "analyzed": results["analyzed"],
            "skipped": results["skipped_today"],
            "partial": results.get("partial", 0),
            "errors": results["errors"],
            "symbols": results["symbols"],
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
    全量可与定时轮并发双跑（重复分析）。现在定时与手动共用稳定名
    DAILY_CYCLE_NAME 同名互斥（在跑则本轮跳过）；资源声明 llm+quote 与其他任务排队。
    trigger="scheduled" 写入 daily_cycle_at，看板区分定时/手动/补跑（DECISION-14）。
    """
    if not trading_days.is_trade_date(today()):
        return
    if jobs.submit(DAILY_CYCLE_NAME, partial(run_daily_cycle, "scheduled"),
                   resources=DAILY_CYCLE_RESOURCES) is None:
        log.info("定时收盘日循环：同名任务已在进行（多半手动触发过），本轮跳过")


def catchup_needed(now_dt: datetime | None = None) -> tuple[bool, str]:
    """启动补跑判定（DECISION-14）：今日交易日、已过 15:20、且今日日循环缺失。

    - daily_cycle_at 是"完成才写"的心跳键（批次二防半程设计：run_daily_cycle 整轮
      跑完后才 set_setting，无 running 残留态——CB-4② 天然免疫，无陈旧 running 判定）；
      读不到或日期 < 今天即视为今日未跑。
    - 非交易日不补跑（is_trade_date 挡；日历确认失败按非交易日处理，宁可少跑）。
    - 历史断档不回补，只管今天（CB-4⑤）。
    返回 (是否需要, 人话原因)。
    """
    n = now_dt or datetime.now()
    tday = n.strftime("%Y-%m-%d")
    if not trading_days.is_trade_date(tday):
        return False, "今日非交易日，不补跑"
    if n.time() < CATCHUP_AFTER:
        return False, "未到 15:20，等定时触发"
    data = None
    try:
        raw = get_setting("daily_cycle_at")
        data = loads(raw) if raw else None
    except Exception as e:
        log.warning("补跑判定读 daily_cycle_at 失败（按未跑处理）: %s", e)
    if data and data.get("date") == tday:
        return False, "今日日循环已完成"
    return True, "今日日循环缺失（服务 15:20 不在场），需补跑"


def catchup_once(now_dt: datetime | None = None) -> bool:
    """同步执行一次补跑判定与提交（start_catchup 的线程体），返回是否提交了补跑。

    走 jobs.submit 稳定名「收盘日循环」（DECISION-13 统一入口）：与手动/定时天然同名
    互斥；若 17:00 抄底扫描在跑，声明 quote 池的日循环自动排队等池（批次三机制，
    CB-4③ 撞车由资源池串行化，无需额外让行逻辑）。提交被同名互斥挡回（在跑）不算失败。
    now_dt 供测试注入时钟（缺省真实时间）。
    """
    try:
        need, reason = catchup_needed(now_dt)
    except Exception:
        log.exception("补跑判定失败（本轮跳过）")
        return False
    if not need:
        log.info("启动补跑检查：无需补跑（%s）", reason)
        return False
    log.info("启动补跑检查：%s，提交补跑任务", reason)
    if jobs.submit(DAILY_CYCLE_NAME, partial(run_daily_cycle, "catchup"),
                   resources=DAILY_CYCLE_RESOURCES) is None:
        log.info("补跑：同名日循环已在进行（手动/定时抢先），不再重复提交")
        return False
    return True


def start_catchup() -> None:
    """启动补跑检查（DECISION-14）：后台守护线程判定，不阻塞服务就绪（CB-4①）。

    判定含交易日历拉取（秒级网络请求），放后台线程保证 lifespan 秒起；补跑本身经
    jobs.submit 在任务线程执行，此处线程只做判定与提交。
    """
    threading.Thread(target=catchup_once, daemon=True, name="daily-catchup").start()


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
            plan = intraday.generate_plan(r["symbol"], automatic=True)
            if plan:
                log.info("做T计划 %s：观察下沿 %s / 上沿 %s / 下行失效 %s",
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


def history_progress(done, total):
    jobs.report(total=total, done=done, current_label="同步交易日" if done < total else "批量计算")


def sync_market(*, scan: bool) -> str:
    """手动与定时共用同一条同步路径。派生统计失败不影响已校验的行情与观察名单。"""
    from . import bottom
    from .datasource import history
    from .review import signals

    try:
        if scan:
            r = bottom.full_scan(progress=history_progress)
            message = (f"全市场扫描完成：清单 {r['universe']} 只、K线成功 {r['kline_ok']}（失败 {r['kline_failed']}），"
                       f"新入池 {r['entered']}、状态流转 {r['transitions']}、出池 {r['exited']}")
        else:
            day = history.latest_closed()
            window = history.window(day, bars=history.HORIZON, sync=True, progress=history_progress)
            message = f"已校验 {len(window.dates)} 个交易日，最新收盘 {window.dates[-1]}"
    finally:
        # 限流中断时，连续有效的尾段也可能已增加。
        for prefix in ("study:", "research:month", "research:preload", "stock:facts:",
                       "retry:research:", "retry:study:", "ctx:", "ind:"):
            cache.invalidate(prefix)
    after_daily_sync()
    try:
        signals.precompute()
    except Exception:
        log.exception("信号统计预计算失败，查看验证页时会重试")
    return message


def _close_now():
    from .datasource import local
    return datetime.now(local.CN)


# 只在原 17:00 任务收到明确的末日文件 404 时，逐次登记一次性任务。
_CLOSE_RETRIES = ((17, 45), (18, 45), (20, 0))


@dataclass(frozen=True)
class _ScheduledScan:
    sched: BackgroundScheduler
    day: str
    account: str

    def active(self):
        from .bottom import FULL_SCAN_KEY
        cfg = get_settings()
        stamp = _close_now()
        if (not cfg.scheduler_enabled or str(cfg.db_path) != self.account
                or self.sched.state != STATE_RUNNING or stamp.date().isoformat() != self.day
                or not dtime(17) <= stamp.time() < dtime(21)):
            return False
        cron = self.sched.get_job("bottom_full_scan")
        return (cron is not None and cron.next_run_time is not None
                and (get_setting(FULL_SCAN_KEY) or "") < self.day + " 16:00:00"
                and trading_days.is_trade_date(self.day) is True)

    def submit(self, attempt=0):
        if not self.active() or jobs.find_running("日线同步"):
            return
        if jobs.submit("抄底全市场扫描", partial(self.run, attempt), resources=("quote",)) is None:
            log.info("定时抄底全市场扫描：上一轮仍在进行，本轮跳过")

    def run(self, attempt):
        from .datasource import history, listings
        jobs.check_cancel()
        if not self.active():
            return "已完成或调度条件已变化，跳过扫描"
        if attempt:
            # 排队期间也可能切换交易日。只在同一完整收盘快照仍可用时重走原校验。
            days = history.closed_days()
            if not days or days[-1] != self.day or (listings.last_close() or {}).get("date") != self.day:
                raise history.HistoryUnavailable("当日收盘日历或快照无法核实，已停止补扫")
        try:
            return sync_market(scan=True)
        except history.DailyNotPublished as exc:
            jobs.check_cancel()
            if exc.day == self.day:
                try:
                    self.defer(attempt)
                except Exception:
                    log.exception("收盘扫描延后任务登记失败，保留本次失败记录")
            raise

    def defer(self, attempt):
        if not self.active():
            return
        now = _close_now()
        for index, (hour, minute) in enumerate(_CLOSE_RETRIES[attempt:], attempt+1):
            when = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if (when - now).total_seconds() >= 15 * 60:
                self.sched.add_job(partial(self.submit, index), "date", run_date=when,
                                   id=f"bottom_retry_{self.day}_{index}", misfire_grace_time=300)
                log.info("当日收盘日线尚未发布，已安排第 %d 次补扫 %s", index, when)
                return


def bottom_full_scan_job(sched=None) -> None:
    """交易日 17:00 增量同步收盘日线。只有已注册的定时任务可安排后续补扫。"""
    if sched is not None:
        now = _close_now()
        if now.hour == 17 and now.minute == 0:
            _ScheduledScan(sched, now.date().isoformat(), str(get_settings().db_path)).submit()
        return
    if not trading_days.is_trade_date(today()):
        return
    if jobs.find_running("日线同步") or jobs.submit(
        "抄底全市场扫描", partial(sync_market, scan=True), resources=("quote",)
    ) is None:
        log.info("定时抄底全市场扫描：上一轮仍在进行，本轮跳过")


def start_scheduler() -> BackgroundScheduler | None:
    settings = get_settings()
    if not settings.scheduler_enabled:
        log.info("调度器未启用（SCHEDULER_ENABLED=false）")
        return None
    sched = BackgroundScheduler(timezone="Asia/Shanghai")
    sched.add_job(refresh_quotes, "interval", minutes=settings.refresh_minutes, id="refresh")
    sched.add_job(monitor_tick, "interval", seconds=15, max_instances=1, coalesce=True, id="monitor")
    sched.add_job(warm_cache_job, "interval", minutes=settings.refresh_minutes, id="warm")
    sched.add_job(after_close_job, "cron", day_of_week="mon-fri", hour=15, minute=20, id="daily_cycle")
    sched.add_job(intraday_plan_job, "cron", day_of_week="mon-fri", hour=9, minute=25, id="tplan")
    sched.add_job(intraday_watch_job, "interval", minutes=settings.refresh_minutes, id="twatch")
    sched.add_job(intraday_expire_job, "cron", day_of_week="mon-fri", hour=15, minute=5, id="texpire")
    sched.add_job(bottom_full_scan_job, "cron", args=(sched,), day_of_week="mon-fri", hour=17, minute=0,
                  id="bottom_full_scan")
    sched.add_job(review_after_sync, "cron", day_of_week="mon-fri", hour=17, minute=5, id="review_after_sync")
    install_v3_jobs(sched)
    sched.start()
    log.info("调度器已启动：每 %d 分钟盘中刷新、做T盯价、自选股缓存预热，09:25 生成做T计划，15:05 计划过期，15:20 收盘流程，17:00 增量同步和扫描，17:05 复盘评估",
             settings.refresh_minutes)
    return sched


def after_daily_sync():
    """只在校验完成后刷新收盘观察池。派生任务失败不改变原有同步结果。"""
    try:
        from . import radar
        radar.refresh_daily()
    except Exception:
        log.exception("收盘观察池计算失败")


def _sample_public():
    from . import tape
    tape.tick()


def _review_private():
    from . import intel
    intel.tick()


def install_v3_jobs(sched):
    """个人和共享 worker 共用，行情采集去重不影响各账户独立复核。"""
    options = dict(max_instances=1, coalesce=True, misfire_grace_time=15)
    sched.add_job(_sample_public, "cron", day_of_week="mon-fri", hour="9-15", second=12,
                  id="tape_v3", **options)
    # 09:25 与 15:00 竞价各只有一分钟窗口，错开采集耗时后再按账户处理。
    sched.add_job(_review_private, "cron", minute="*", second=45, id="intel_v3", **options)
    sched.add_job(after_daily_sync, "date", id="radar_start_v3", misfire_grace_time=None)
