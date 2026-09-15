"""批次四第一段·DECISION-14 测试（B1 错过补跑：启动补跑三态 / 行级幂等 / 补跑可见性）。

全离线 mock：交易日历、分析器、结算/评估全 monkeypatch，不触发任何真 LLM/网络。
"""
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer, intraday, jobs, scheduler, trading_days
from stock_monitor.db import dumps, get_db, get_setting, loads, set_setting, today
from stock_monitor.main import app
from stock_monitor.paper import engine as engine_mod
from stock_monitor.review import evaluator as evaluator_mod
from stock_monitor.web import routes

client = TestClient(app)  # 不进 with：不触发 lifespan（不起调度器/补跑/预热线程）


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """离线兜底：交易日历 mock、行情概览 mock、预热不拉网、缓存清空。"""
    monkeypatch.setattr(trading_days, "is_trade_date", lambda d: True)
    monkeypatch.setattr(routes.market, "market_overview",
                        lambda: {"china": [], "overseas": [], "usdcny": None})
    monkeypatch.setattr(routes, "_warm_async", lambda symbols=None: None)
    routes.cache._cache.clear()
    yield
    routes.cache._cache.clear()


@pytest.fixture
def jobs_clean():
    """jobs 模块状态隔离（任务表/同股登记/资源池）。"""
    jobs._jobs.clear()
    jobs._sym_locks.clear()
    jobs._pools.clear()
    jobs._pool_sizes.clear()
    yield
    jobs._jobs.clear()
    jobs._sym_locks.clear()
    jobs._pools.clear()
    jobs._pool_sizes.clear()


def _insert_symbol(symbol="600519", name="贵州茅台"):
    with get_db() as db:
        db.execute(
            "INSERT INTO watchlist (symbol, name, added_at) VALUES (?, ?, datetime('now','localtime'))",
            (symbol, name))


def _insert_analysis(symbol="600519", decision="hold", version="v1", created=None):
    with get_db() as db:
        db.execute(
            """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                     strategy_version, snapshot, created_at)
               VALUES (?, ?, ?, 0.6, '[]', '[]', 's', ?, '{}', ?)""",
            (symbol, symbol, decision, version, created or f"{today()} 10:00:00"))


def _now(hh: int, mm: int) -> datetime:
    """以真实「今天」为基准构造判定时钟（防测试机日期与硬编码日期不一致）。"""
    d = datetime.strptime(today(), "%Y-%m-%d")
    return d.replace(hour=hh, minute=mm)


def _mock_cycle_deps(monkeypatch, calls=None):
    """日循环依赖 mock：analyze 记录调用、结算/评估零副作用。"""
    def fake_analyze(symbol, strategy_version="v1", extra_evidence=None):
        if calls is not None:
            calls.append(symbol)
        return {"id": 1, "symbol": symbol, "decision": "hold", "confidence": 0.5, "name": symbol}
    monkeypatch.setattr(analyzer, "analyze", fake_analyze)
    monkeypatch.setattr(engine_mod, "handle_decision", lambda record: None)
    monkeypatch.setattr(engine_mod, "settle", lambda: {"filled": 0, "closed": 0, "skipped": 0})
    monkeypatch.setattr(evaluator_mod, "evaluate_pending", lambda: 0)
    monkeypatch.setattr(intraday, "evaluate_events_t1", lambda: 0)


# ---------------- 补跑触发三态（DECISION-14） ----------------

class TestCatchupNeeded:
    """catchup_needed 三态：未到 15:20 / 今日已跑 / 需补跑（另加非交易日边界）。"""

    def test_before_1520_no_catchup(self, tmp_db):
        # 15:20 前启动：等定时触发，不补跑
        need, reason = scheduler.catchup_needed(_now(10, 0))
        assert need is False and "15:20" in reason

    def test_already_run_today_no_catchup(self, tmp_db):
        set_setting("daily_cycle_at", dumps({"date": today(), "time": "15:30"}))
        need, reason = scheduler.catchup_needed(_now(19, 0))
        assert need is False and "已完成" in reason

    def test_missing_or_stale_mark_needs_catchup(self, tmp_db):
        # 键缺失（从未跑过）
        need, _ = scheduler.catchup_needed(_now(19, 40))
        assert need is True
        # 键是昨天（15:20 服务不在场）
        set_setting("daily_cycle_at", dumps({"date": "2026-09-13", "time": "15:30"}))
        need, reason = scheduler.catchup_needed(_now(19, 40))
        assert need is True and "补跑" in reason

    def test_non_trade_date_no_catchup(self, tmp_db, monkeypatch):
        monkeypatch.setattr(trading_days, "is_trade_date", lambda d: False)
        need, reason = scheduler.catchup_needed(_now(19, 40))
        assert need is False and "非交易日" in reason


class TestCatchupSubmit:
    """补跑走 jobs.submit 统一入口：稳定名/资源/trigger=catchup；在跑不重复提交。"""

    def test_catchup_once_submits_with_trigger(self, tmp_db, monkeypatch):
        captured = {}
        monkeypatch.setattr(jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, fn=fn, kw=kw) or "job1")
        assert scheduler.catchup_once(_now(19, 40)) is True  # 注入时钟：已过 15:20 且今日未跑
        assert captured["name"] == scheduler.DAILY_CYCLE_NAME  # 稳定名与手动/定时天然互斥
        assert captured["fn"].func is scheduler.run_daily_cycle
        assert captured["fn"].args == ("catchup",)  # 补跑标记 → daily_cycle_at.trigger
        assert captured["kw"]["resources"] == scheduler.DAILY_CYCLE_RESOURCES

    def test_catchup_once_skipped_when_no_need(self, tmp_db, monkeypatch):
        set_setting("daily_cycle_at", dumps({"date": today(), "time": "15:30"}))
        called = []
        monkeypatch.setattr(jobs, "submit", lambda *a, **kw: called.append(a))
        assert scheduler.catchup_once(_now(19, 40)) is False
        assert called == []

    def test_catchup_once_not_duplicated_when_running(self, tmp_db, monkeypatch):
        # 同名日循环在跑（手动/定时抢先）：submit 被同名互斥挡回 → 不算失败不崩
        monkeypatch.setattr(jobs, "submit", lambda *a, **kw: None)
        assert scheduler.catchup_once(_now(19, 40)) is False

    def test_run_daily_route_trigger_manual(self, tmp_db, monkeypatch):
        captured = {}
        monkeypatch.setattr(routes.jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, fn=fn) or "job1")
        resp = client.post("/run/daily", follow_redirects=False)
        assert resp.status_code == 303
        assert captured["fn"].args == ("manual",)  # 手动入口 trigger 标记

    def test_lifespan_skips_catchup_without_scheduler(self):
        # 调度器关闭（SCHEDULER_ENABLED=false）时 lifespan 不挂补跑——源码护栏
        import inspect

        src = inspect.getsource(__import__("stock_monitor.main", fromlist=["lifespan"]).lifespan)
        assert "start_catchup" in src and "if sched" in src


# ---------------- 行级幂等（DECISION-14/CB-4④） ----------------

class TestRowLevelIdempotency:
    """当日同版本已分析则跳过（手动分析算）；结算/评估仍全跑。"""

    def test_skips_analyzed_today(self, tmp_db, jobs_clean, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _insert_symbol("000858", "五粮液")
        _insert_analysis("600519", created=f"{today()} 13:27:00")  # 手动分析过（当日 v1）
        calls = []
        _mock_cycle_deps(monkeypatch, calls)
        results = scheduler.run_daily_cycle()
        assert calls == ["000858"]  # 已分析的不重复落库
        assert results["skipped_today"] == 1 and results["analyzed"] == 1
        with get_db() as db:
            n = db.execute("SELECT COUNT(*) AS n FROM analyses WHERE symbol='600519'").fetchone()["n"]
        assert n == 1  # 无重复行（根因 §4.1 的 002747 同日重复实证修复）

    def test_other_version_or_yesterday_not_skipped(self, tmp_db, jobs_clean, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _insert_symbol("000858", "五粮液")
        # bottom 版本（抄底评估）不算 v1 已分析；昨日 v1 也不算
        _insert_analysis("600519", version="bottom", created=f"{today()} 12:00:00")
        yday = (datetime.strptime(today(), "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        _insert_analysis("000858", created=f"{yday} 12:00:00")
        calls = []
        _mock_cycle_deps(monkeypatch, calls)
        results = scheduler.run_daily_cycle()
        assert sorted(calls) == ["000858", "600519"]
        assert results["skipped_today"] == 0

    def test_settle_and_evaluate_still_run_when_all_skipped(self, tmp_db, jobs_clean, monkeypatch):
        """全跳过时结算/评估必须全跑（CB-4④：无论跳过几只，settle/evaluate 不受影响）。"""
        _insert_symbol("600519", "贵州茅台")
        _insert_analysis("600519", created=f"{today()} 13:27:00")
        calls = []
        _mock_cycle_deps(monkeypatch, calls)
        marks = {"settle": 0, "evaluate": 0}
        monkeypatch.setattr(engine_mod, "settle", lambda: marks.update(settle=marks["settle"] + 1)
                            or {"filled": 0, "closed": 0, "skipped": 0})
        monkeypatch.setattr(evaluator_mod, "evaluate_pending",
                            lambda: marks.update(evaluate=marks["evaluate"] + 1) or 0)
        results = scheduler.run_daily_cycle()
        assert results["analyzed"] == 0 and results["skipped_today"] == 1
        assert marks == {"settle": 1, "evaluate": 1}

    def test_daily_cycle_at_carries_trigger_and_skipped(self, tmp_db, jobs_clean, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _insert_analysis("600519", created=f"{today()} 13:27:00")
        _mock_cycle_deps(monkeypatch)
        scheduler.run_daily_cycle("catchup")  # 补跑路径（默认参数=manual 另行覆盖）
        data = loads(get_setting("daily_cycle_at"))
        assert data["trigger"] == "catchup"
        assert data["skipped"] == 1 and data["analyzed"] == 0

    def test_default_trigger_is_manual(self, tmp_db, jobs_clean, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _mock_cycle_deps(monkeypatch)
        scheduler.run_daily_cycle()  # 旧调用方式（无参）不破——默认 manual
        assert loads(get_setting("daily_cycle_at"))["trigger"] == "manual"

    def test_progress_reports_skipped(self, tmp_db, jobs_clean, monkeypatch):
        """跳过计入结构化进度 skipped 字段（前端显示「跳过 N」）。"""
        _insert_symbol("600519", "贵州茅台")
        _insert_symbol("000858", "五粮液")
        _insert_analysis("600519", created=f"{today()} 13:27:00")
        calls = []
        _mock_cycle_deps(monkeypatch, calls)
        job_id = jobs.submit(scheduler.DAILY_CYCLE_NAME, scheduler.run_daily_cycle,
                             resources=scheduler.DAILY_CYCLE_RESOURCES)

        def _wait_done(timeout=5.0):
            import time as _t
            deadline = _t.time() + timeout
            while _t.time() < deadline:
                if jobs.get(job_id)["status"] in ("done", "error"):
                    return True
                _t.sleep(0.02)
            raise AssertionError("任务未结束")

        _wait_done()
        entry = next(j for j in jobs.summary()["recent_done"] if j["name"] == "收盘日循环")
        assert entry["progress"]["skipped"] == 1 and entry["progress"]["done"] == 1


# ---------------- 补跑可见性（DECISION-14：今日要点区补跑行） ----------------

class TestBriefCatchupDisplay:
    def _render(self, brief):
        tpl = __import__("stock_monitor.web.routes", fromlist=["templates"]).templates
        return tpl.env.get_template("dashboard.html").render(
            llm_ok=True, overview={"china": [], "overseas": [], "usdcny": None},
            account={"equity": 0, "cash": 0, "market_value": 0, "total_pnl": 0, "total_pnl_pct": 0},
            rows=[], badge={"buy": "买入", "hold": "观望", "avoid": "回避"},
            hbadge={"exit": ("avoid", "离场")}, t_events=[], t_event_label={},
            alerts=[], alert_kind={}, err=None, msg=None, brief=brief,
        )

    def test_brief_passes_trigger_through(self, tmp_db):
        set_setting("daily_cycle_at", dumps({
            "date": today(), "time": "19:40", "trigger": "catchup",
            "analyzed": 8, "skipped": 2, "errors": 0, "symbols": 10,
            "evaluated": 5}))
        b = routes._today_brief(now_dt=datetime(2026, 9, 14, 20, 0))
        assert b["cycle"]["state"] == "run"
        assert b["cycle"]["trigger"] == "catchup" and b["cycle"]["skipped"] == 2

    def test_dashboard_renders_catchup_line(self, tmp_db):
        set_setting("daily_cycle_at", dumps({
            "date": today(), "time": "19:40", "trigger": "catchup",
            "analyzed": 8, "skipped": 2, "errors": 0, "symbols": 10,
            "settle_filled": 0, "settle_closed": 1, "settle_skipped": 0, "evaluated": 5}))
        b = routes._today_brief(now_dt=datetime(2026, 9, 14, 20, 0))
        html = self._render(brief=b)
        assert "补跑" in html and "19:40" in html
        assert "跳过 2" in html and "分析 8 只" in html and "评估 5 条" in html

    def test_scheduled_line_not_marked_catchup(self, tmp_db):
        set_setting("daily_cycle_at", dumps({
            "date": today(), "time": "15:30", "trigger": "scheduled",
            "analyzed": 8, "skipped": 0, "errors": 0, "symbols": 8, "evaluated": 0}))
        b = routes._today_brief(now_dt=datetime(2026, 9, 14, 16, 0))
        html = self._render(brief=b)
        assert "补跑" not in html and "今日日循环已跑" in html and "定时" in html

    def test_legacy_mark_without_trigger_still_renders(self, tmp_db):
        # 批次二写入的旧键（无 trigger 字段）不破——按普通已跑渲染
        set_setting("daily_cycle_at", dumps({
            "date": today(), "time": "15:30", "analyzed": 8, "errors": 0, "symbols": 8}))
        b = routes._today_brief(now_dt=datetime(2026, 9, 14, 16, 0))
        html = self._render(brief=b)
        assert "今日日循环已跑" in html and "补跑" not in html
