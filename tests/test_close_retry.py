"""定时全市场扫描的当日发布延迟补偿，完全离线。"""
from datetime import datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from stock_monitor import bottom, db, jobs, scheduler
from stock_monitor.datasource import history, listings, local

DAY = "2026-12-15"
CLOSE = datetime(2026, 12, 15, 17, 0, tzinfo=local.CN)


@pytest.fixture
def timer(tmp_db, monkeypatch):
    clock = SimpleNamespace(now=CLOSE)
    calls, tasks, delayed = [], [], []
    cfg = SimpleNamespace(db_path=tmp_db, scheduler_enabled=True)
    sched = SimpleNamespace(state=1, get_job=lambda key: SimpleNamespace(next_run_time=CLOSE+timedelta(days=1)))

    def register(fn, trigger, **kw):
        assert trigger == "date" and kw["run_date"].date() == CLOSE.date()
        delayed.append((fn, kw["run_date"]))

    def submit(name, fn, **kw):
        assert name == "抄底全市场扫描" and kw == {"resources": ("quote",)}
        tasks.append(fn)
        return "id"

    sched.add_job = register
    monkeypatch.setattr(scheduler, "_close_now", lambda: clock.now)
    monkeypatch.setattr(scheduler, "get_settings", lambda: cfg)
    monkeypatch.setattr(scheduler.trading_days, "is_trade_date", lambda d: d == DAY)
    monkeypatch.setattr(jobs, "find_running", lambda name: None)
    monkeypatch.setattr(jobs, "submit", submit)
    monkeypatch.setattr(history, "closed_days", lambda: [DAY])
    monkeypatch.setattr(listings, "last_close", lambda: {"date":DAY})
    monkeypatch.setattr(scheduler, "after_daily_sync", lambda: calls.append("radar"))
    from stock_monitor.review import signals
    monkeypatch.setattr(signals, "precompute", lambda: calls.append("signals"))
    return SimpleNamespace(sched=sched, cfg=cfg, clock=clock, calls=calls, tasks=tasks, delayed=delayed)


def unavailable(**kwargs):
    raise history.DailyNotPublished(DAY)


def fail_once(timer, monkeypatch):
    monkeypatch.setattr(bottom, "full_scan", unavailable)
    scheduler.bottom_full_scan_job(timer.sched)
    with pytest.raises(history.DailyNotPublished):
        timer.tasks.pop()()
    assert len(timer.delayed) == 1 and not timer.calls


def fire(timer):
    fn, when = timer.delayed.pop()
    assert when > timer.clock.now
    timer.clock.now = when
    fn()


def test_followup_calls_original_scan_once(timer, monkeypatch):
    fail_once(timer, monkeypatch)
    fire(timer)
    with pytest.raises(history.DailyNotPublished):
        timer.tasks.pop()()
    assert len(timer.delayed) == 1
    fire(timer)

    def ready(progress):
        timer.calls.append("original")
        db.set_setting(bottom.FULL_SCAN_KEY, DAY + " 18:45:01")
        return dict(universe=10,kline_ok=10,kline_failed=0,entered=1,transitions=0,exited=0)
    monkeypatch.setattr(bottom, "full_scan", ready)
    assert "全市场扫描完成" in timer.tasks.pop()()
    assert timer.calls == ["original", "radar", "signals"] and not timer.delayed


def test_bounded_and_no_manual_retry(timer, monkeypatch):
    fail_once(timer, monkeypatch)
    for _ in range(3):
        fire(timer)
        with pytest.raises(history.DailyNotPublished):
            timer.tasks.pop()()
    with pytest.raises(history.DailyNotPublished):
        scheduler.sync_market(scan=True)
    assert not timer.delayed and not timer.calls


@pytest.mark.parametrize("mode", ["disabled", "paused", "removed", "success", "holiday", "other_account", "busy", "next_day"])
def test_stops_before_submission(timer, monkeypatch, mode):
    fail_once(timer, monkeypatch)
    if mode == "disabled":
        timer.cfg.scheduler_enabled = False
    elif mode == "paused":
        timer.sched.state = 2
    elif mode == "removed":
        timer.sched.get_job = lambda key: None
    elif mode == "other_account":
        timer.cfg.db_path = "other"
    elif mode == "success":
        db.set_setting(bottom.FULL_SCAN_KEY, DAY+" 17:26:00")
    elif mode == "holiday":
        monkeypatch.setattr(scheduler.trading_days, "is_trade_date", lambda d: False)
    elif mode == "busy":
        monkeypatch.setattr(jobs, "find_running", lambda name: True)
    elif mode == "next_day":
        timer.clock.now += timedelta(days=1)
        timer.delayed.pop()[0]()
        assert not timer.tasks
        return
    fire(timer)
    assert not timer.tasks and not timer.delayed


@pytest.mark.parametrize("exc", [history.HistoryUnavailable("日线源限流"), history.HistoryUnavailable("覆盖冲突"),
                                 jobs.Cancelled(), ValueError("404")])
def test_other_failures_not_retried(timer, monkeypatch, exc):
    def fail(**kwargs):
        raise exc
    monkeypatch.setattr(bottom, "full_scan", fail)
    scheduler.bottom_full_scan_job(timer.sched)
    with pytest.raises(type(exc)):
        timer.tasks.pop()()
    assert not timer.delayed and not timer.calls


@pytest.mark.parametrize("case", ["not_published", "429", "403", "500", "timeout", "redirect",
                                  "damaged", "older", "two_missing", "partial", "short"])
def test_only_original_404_after_valid_history(tmp_path, monkeypatch, case):
    root = tmp_path / "public"
    folder = root / "market-days"
    folder.mkdir(parents=True)
    days = [(CLOSE.date()-timedelta(days=n)).isoformat() for n in range(history.HORIZON-1, -1, -1)]
    if case == "short":
        days = days[1:]
    missing = {"older": {days[-2]}, "two_missing": set(days[-2:]), "damaged": set()}.get(case, {DAY})
    for day in days:
        if day not in missing:
            (folder / (day+".csv")).write_text("local")

    def daily(path, stamp):
        if path.stem == DAY and case == "damaged":
            raise history.HistoryUnavailable("文件不完整")

    def respond(request):
        if case == "timeout":
            raise httpx.ReadTimeout("offline", request=request)
        if case == "redirect" and not request.url.path.endswith("missing"):
            return httpx.Response(302, headers={"Location":"/missing"})
        return httpx.Response(int(case) if case.isnumeric() else 404)

    client = httpx.Client
    monkeypatch.setattr(history, "_days", lambda *args: days)
    monkeypatch.setattr(history, "_daily", daily)
    monkeypatch.setattr(history, "_next_request", 0)
    monkeypatch.setattr(local, "market_dir", lambda: root)
    monkeypatch.setattr(history.httpx, "Client",
                        lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    progress = []
    with pytest.raises(history.HistoryUnavailable) as err:
        history.window(DAY, bars=history.HORIZON, sync=True, partial=case=="partial",
                       progress=lambda done,total: progress.append((done,total)))
    if case == "not_published":
        assert progress == [(120,121)]
        assert err.value.day == DAY and type(err.value) is history.DailyNotPublished
    else:
        assert type(err.value) is history.HistoryUnavailable


@pytest.mark.parametrize("case", ["calendar", "stale", "queued", "already_done", "cancel"])
def test_revalidate_before_running(timer, monkeypatch, case):
    fail_once(timer, monkeypatch)
    fire(timer)
    fn = timer.tasks.pop()
    if case == "calendar":
        monkeypatch.setattr(history, "closed_days", lambda: [])
    if case == "stale":
        monkeypatch.setattr(listings, "last_close", lambda: {"date":"2026-12-14"})
    if case == "queued":
        timer.clock.now += timedelta(days=1)
    if case == "already_done":
        db.set_setting(bottom.FULL_SCAN_KEY, DAY+" 17:40:00")
    if case == "cancel":
        def stop():
            raise jobs.Cancelled()
        monkeypatch.setattr(jobs, "check_cancel", stop)
    monkeypatch.setattr(bottom, "full_scan", lambda **kw: pytest.fail("不应重扫"))
    if case in ("queued", "already_done"):
        assert "跳过" in fn()
    else:
        with pytest.raises(jobs.Cancelled if case == "cancel" else history.HistoryUnavailable):
            fn()
    assert not timer.delayed and not timer.calls


def test_submit_atomic_conflict(tmp_db, monkeypatch):
    monkeypatch.setattr(jobs, "_jobs", {"one":{"name":"日线同步", "status":"queued"}})
    assert jobs.submit("抄底全市场扫描", lambda: None) is None
    jobs._jobs["one"].update(name="抄底全市场扫描",status="running")
    assert jobs.submit("日线同步", lambda: None) is None


def test_different_day_or_rate_limit_stops_followup(timer, monkeypatch):
    fail_once(timer, monkeypatch)
    fire(timer)

    def stale(**kw):
        raise history.DailyNotPublished("2026-12-14")
    monkeypatch.setattr(bottom, "full_scan", stale)
    with pytest.raises(history.DailyNotPublished):
        timer.tasks.pop()()
    assert not timer.delayed


def test_real_scheduler_registration_is_in_memory(tmp_db, monkeypatch):
    monkeypatch.setattr(scheduler, "get_settings", lambda: SimpleNamespace(scheduler_enabled=True,refresh_minutes=5))
    # 只核对注册参数，不启动线程，不拉取行情。
    monkeypatch.setattr(scheduler.BackgroundScheduler, "start", lambda s: None)
    sched = scheduler.start_scheduler()
    job = sched.get_job("bottom_full_scan")
    assert job.args == (sched,) and job.func is scheduler.bottom_full_scan_job
    assert "hour='17'" in str(job.trigger) and "minute='0'" in str(job.trigger)
    assert not any(j.id.startswith("bottom_retry_") for j in sched.get_jobs())


def test_only_registered_1700_task(timer, monkeypatch):
    timer.clock.now = CLOSE + timedelta(hours=1)
    scheduler.bottom_full_scan_job(timer.sched)
    assert not timer.tasks and not timer.delayed
    monkeypatch.setattr(bottom, "full_scan", unavailable)
    monkeypatch.setattr(scheduler, "today", lambda: DAY)
    scheduler.bottom_full_scan_job()
    with pytest.raises(history.DailyNotPublished):
        timer.tasks.pop()()
    assert not timer.delayed


def test_later_rate_limit_stops_chain(timer, monkeypatch):
    fail_once(timer, monkeypatch)
    fire(timer)
    def limited(**kwargs):
        raise history.HistoryUnavailable("日线源限流")
    monkeypatch.setattr(bottom, "full_scan", limited)
    with pytest.raises(history.HistoryUnavailable,match="限流"):
        timer.tasks.pop()()
    assert not timer.delayed and not timer.calls
