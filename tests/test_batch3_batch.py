"""批次三测试（DECISION-11 勾选批量 / DECISION-12 结构化进度与落库 / DECISION-13 资源池与互斥），全离线 mock。

并发行为用真实线程 + Event 控制（不用 sleep 猜时序）；全量断言不触发任何真 LLM。
"""
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer, intraday, jobs, scheduler, trading_days
from stock_monitor.config import get_settings
from stock_monitor.db import dumps, get_db, today
from stock_monitor.main import app
from stock_monitor.paper import engine as engine_mod
from stock_monitor.review import evaluator as evaluator_mod
from stock_monitor.web import routes

client = TestClient(app)  # 不进 with：不触发 lifespan（不起调度器/预热线程）

TPL_DIR = Path(__file__).parents[1] / "src/stock_monitor/web/templates"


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
    """jobs 模块状态隔离（任务表/同股登记/资源池），测后清理不留线程持有的信号量。"""
    jobs._jobs.clear()
    jobs._sym_locks.clear()
    jobs._pools.clear()
    jobs._pool_sizes.clear()
    yield
    jobs._jobs.clear()
    jobs._sym_locks.clear()
    jobs._pools.clear()
    jobs._pool_sizes.clear()


def _insert_symbol(symbol="600519", name="贵州茅台", cost=None, qty=None):
    with get_db() as db:
        db.execute(
            "INSERT INTO watchlist (symbol, name, cost_price, quantity, added_at) "
            "VALUES (?, ?, ?, ?, datetime('now','localtime'))",
            (symbol, name, cost, qty))


def _insert_analysis(symbol="600519", name="贵州茅台", decision="hold", version="v1", created=None):
    with get_db() as db:
        db.execute(
            """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                     strategy_version, snapshot, created_at)
               VALUES (?, ?, ?, 0.6, '[]', '[]', 's', ?, '{}', ?)""",
            (symbol, name, decision, version, created or f"{today()} 15:30:00"))


def _loc(resp) -> str:
    """303 Location 解码后的可读文案（中文经 quote 编码）。"""
    from urllib.parse import unquote

    assert resp.status_code == 303, resp.status_code
    return unquote(resp.headers["location"])


def _mock_llm_key(monkeypatch, ok=True):
    monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": "k" if ok else ""})


def _wait(predicate, timeout=5.0, step=0.02):
    """轮询等待条件成立（真实线程时序），超时抛 AssertionError。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(step)
    raise AssertionError("等待超时")


def _mock_analyze(monkeypatch, ok_results=None, fail_symbols=(), calls=None):
    """批量/单股分析 mock：ok_results 逐只返回记录，fail_symbols 中的代码抛 429。"""
    ok_results = ok_results or {}

    def fake(symbol, strategy_version="v1", extra_evidence=None):
        if calls is not None:
            calls.append(symbol)
        if symbol in fail_symbols:
            raise analyzer.LLMError("接口返回 429: rate limited")
        return {"id": 100 + len(ok_results), "symbol": symbol, "name": ok_results.get(symbol, symbol),
                "decision": "hold", "confidence": 0.5}

    monkeypatch.setattr(routes.analyzer, "analyze", fake)


# ---------------- DECISION-11 · C1 默认勾选 / 估算 / 批量端点 ----------------

class TestBatchDefaults:
    """默认勾选规则：今日未分析者优先 + 有真实持仓优先；mock 不算今日已分析。"""

    def test_flags(self, tmp_db, monkeypatch):
        _insert_symbol("600001", "今日已分析", cost=10.0, qty=100)   # 持仓+今日已分析
        _insert_symbol("600002", "持仓未分析", cost=10.0, qty=100)   # 持仓+从未分析
        _insert_symbol("600003", "无仓今日已分析")                    # 无仓+今日已分析
        _insert_symbol("600004", "无仓昨日分析")                      # 无仓+昨日分析
        _insert_symbol("600005", "无仓仅mock")                       # 无仓+今日 mock（不算）
        _insert_analysis("600001", "今日已分析", created=f"{today()} 15:30:00")
        _insert_analysis("600003", "无仓今日已分析", created=f"{today()} 15:30:00")
        _insert_analysis("600004", "无仓昨日分析", created="2026-01-01 15:30:00")
        _insert_analysis("600005", "无仓仅mock", version="mock", created=f"{today()} 15:30:00")
        rows, _ = routes._watchlist_rows()
        flags = {r["symbol"]: (r["analyzed_today"], r["batch_default"]) for r in rows}
        assert flags["600001"] == (True, True)    # 有持仓：即使今日已分析也默认勾选（持仓优先）
        assert flags["600002"] == (False, True)   # 持仓未分析
        assert flags["600003"] == (True, False)   # 今日已分析且无持仓：不默认勾
        assert flags["600004"] == (False, True)   # 昨日分析：今日未分析 → 勾
        assert flags["600005"] == (False, True)   # mock 不算今日已分析 → 勾

    def test_page_renders_defaults_and_marker(self, tmp_db, monkeypatch):
        _insert_symbol("600001", "甲", cost=10.0, qty=100)
        _insert_symbol("600002", "乙")
        _insert_analysis("600001", "甲", created=f"{today()} 15:30:00")
        html = client.get("/").text
        # 600001（持仓）默认勾选、600002（今日未分析）默认勾选；未分析行有突出标记
        assert html.count('class="batch-check"') == 2
        assert 'data-symbol="600001" data-name="甲" onchange="recalcBatch()" checked' in html
        assert 'data-symbol="600002" data-name="乙" onchange="recalcBatch()" checked' in html
        assert "今日未分析" in html
        assert "上次分析" in html  # 每行标注上次分析时间
        assert "默认勾选：今日未分析的优先 + 有持仓的全选" in html  # 规则一句话可见


def _post_batch(*symbols):
    """提交批量分析表单（重复 symbols 多值字段；httpx 对 list[tuple] data 已弃用，用裸 urlencoded）。"""
    from urllib.parse import urlencode

    body = urlencode([("symbols", s) for s in symbols])
    return client.post("/analyze/batch", content=body,
                       headers={"Content-Type": "application/x-www-form-urlencoded"},
                       follow_redirects=False)


class TestBatchEndpoint:
    """POST /analyze/batch：参数校验 / 单任务稳定名 / 成本估算文案。"""

    def test_empty_symbols_rejected(self, tmp_db):
        r = _post_batch("")  # 空值：去重去空后为空 → err（不发起任务）
        assert "未勾选任何股票" in _loc(r)

    def test_unknown_symbol_rejected(self, tmp_db):
        r = _post_batch("600519", "999999")
        assert "不在自选股中" in _loc(r) and "999999" in _loc(r)

    def test_requires_llm_key(self, tmp_db, monkeypatch):
        _insert_symbol("600519")
        _mock_llm_key(monkeypatch, ok=False)
        r = _post_batch("600519")
        assert "未配置 LLM API Key" in _loc(r)

    def test_single_stable_task_with_cost_estimate(self, tmp_db, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _insert_symbol("000858", "五粮液")
        _mock_llm_key(monkeypatch)
        captured = {}
        monkeypatch.setattr(routes.jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw) or "job1")
        r = _post_batch("600519", "000858", "600519")  # 重复代码去重 → 2 只
        assert captured["name"] == "批量分析"  # 单任务稳定名（不是 N 个 analyze:{sym}）
        assert captured["kw"] == {"resources": ("llm",), "exclusive": False}  # 重复提交排队而非拒绝
        assert "已提交批量分析 2 只" in _loc(r)
        assert "0.02~0.04" in _loc(r)  # 2×0.01~2×0.02 元（估算）

    def test_batch_route_registered_before_path_param(self, tmp_db, monkeypatch):
        """路由次序护栏：/analyze/batch 不能被 /analyze/{symbol} 吞掉（否则按代码 "batch" 提交）。"""
        _insert_symbol("600519")
        _mock_llm_key(monkeypatch)
        captured = {}
        monkeypatch.setattr(routes.jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name) or "job1")
        _post_batch("600519")
        assert captured["name"] == "批量分析"

    def test_page_has_estimate_confirm_and_controls(self, tmp_db):
        html = client.get("/").text
        assert "元（估算）" in html and "单只 30~90 秒" in html       # 提交前确认文案
        assert 'id="check-all"' in html and 'id="btn-batch"' in html  # 全选框与批量按钮
        assert "formaction" not in html  # 「跑一轮」不再借 add 表单的 formaction 藏在输入框旁
        assert "跑一轮：全量分析→结算→复盘" in html
        assert html.index('action="/run/daily"') > html.index('action="/watchlist/add"')  # 独立位置


class TestBatchTaskBody:
    """批量任务体：逐只 analyze + handle_decision（buy 照常进模拟盘）、不含结算、逐项容错。"""

    def test_batch_analyzes_and_handles_decision_no_settle(self, tmp_db, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _insert_symbol("000858", "五粮液")
        _insert_analysis("600519", "贵州茅台", created="2026-01-01 15:30:00")  # id=1，供 trade_id 回写
        calls, decided, settled = [], [], []
        monkeypatch.setattr(routes.analyzer, "analyze", lambda s, **kw: (calls.append(s) or {
            "id": 1, "symbol": s, "name": s, "decision": "buy", "confidence": 0.6}))
        monkeypatch.setattr(engine_mod, "handle_decision",
                            lambda record, **kw: decided.append(record["symbol"]) or 77)
        monkeypatch.setattr(engine_mod, "settle", lambda: settled.append(1) or {})
        text = routes._run_batch(["600519", "000858"], {"600519": "贵州茅台", "000858": "五粮液"})
        assert calls == ["600519", "000858"]
        assert decided == ["600519", "000858"]  # buy 照常进模拟盘（handle_decision）
        assert settled == []  # 不夹带结算
        assert "成功 2 · 失败 0" in text
        with get_db() as db:  # trade_id 回写（id=1 的 analyses 行）
            assert db.execute("SELECT trade_id FROM analyses WHERE id=1").fetchone()["trade_id"] == 77

    def test_single_failure_does_not_break_batch(self, tmp_db, monkeypatch):
        _insert_symbol("600519")
        _insert_symbol("000858")
        calls = []
        _mock_analyze(monkeypatch, ok_results={"600519": "贵州茅台", "000858": "五粮液"},
                      fail_symbols={"000858"}, calls=calls)
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        text = routes._run_batch(["600519", "000858"], {"600519": "贵州茅台", "000858": "五粮液"})
        assert calls == ["600519", "000858"]  # 失败不中断
        assert "成功 1 · 失败 1" in text
        assert "接口限流" in text  # 人话分类
        assert "接口返回 429" not in text and "rate limited" not in text  # 不拼原始异常

    def test_busy_symbol_skipped_with_reason(self, tmp_db, monkeypatch):
        _insert_symbol("600519")
        _insert_symbol("000858")
        calls = []
        _mock_analyze(monkeypatch, ok_results={"600519": "贵州茅台"}, calls=calls)
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        assert jobs.try_acquire_symbol("000858", "单股分析")  # 单股分析正在跑 000858
        try:
            text = routes._run_batch(["600519", "000858"], {"600519": "贵州茅台", "000858": "五粮液"})
        finally:
            jobs.release_symbol("000858", "单股分析")
        assert calls == ["600519"]  # 同股不双跑
        assert "该股正由「单股分析」分析，本轮跳过" in text and "成功 1 · 失败 1" in text  # L2C-3 文案带占用者
        assert jobs.symbol_owner("000858") is None  # 批量未占用他人持有的锁


# ---------------- DECISION-12 · C2 进度上报 / 落库 / 人话分类 ----------------

class TestProgressReport:
    def test_report_outside_thread_is_noop(self, tmp_db):
        jobs.report(total=3, done=1)  # 不在任务线程：不抛错、无副作用
        assert jobs.summary()["running"] == []

    def test_progress_visible_in_summary_and_status(self, tmp_db, jobs_clean, monkeypatch):
        _mock_llm_key(monkeypatch)
        started = threading.Event()
        release = threading.Event()

        def task():
            jobs.report(total=3, done=0, failed=0, current_label="")
            started.set()
            release.wait(5)
            jobs.report(done=2, failed=1, current_label="贵州茅台",
                        failures=[{"symbol": "x", "name": "某股", "reason": "分析超时（模型长时间未返回，可稍后重试）"}])
            return "批量分析完成：成功 2 · 失败 1"

        job_id = jobs.submit("批量分析", task, resources=("llm",), exclusive=False)
        assert started.wait(5)
        s = jobs.summary()
        entry = next(j for j in s["running"] if j["name"] == "批量分析")
        assert entry["progress"]["total"] == 3
        release.set()
        _wait(lambda: jobs.get(job_id)["status"] == "done")
        # /jobs/status 带进度；结束后 recent_done 仍带进度与失败清单
        payload = client.get("/jobs/status").json()
        done_entry = next(j for j in payload["recent_done"] if j["name"] == "批量分析")
        assert done_entry["progress"]["done"] == 2 and done_entry["progress"]["failed"] == 1
        assert done_entry["progress"]["failures"][0]["reason"].startswith("分析超时")
        assert done_entry["result"].startswith("批量分析完成")


class TestJobRunsPersistence:
    def test_batch_run_recorded(self, tmp_db, jobs_clean, monkeypatch):
        _mock_analyze(monkeypatch, ok_results={"600519": "贵州茅台"})
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        job_id = jobs.submit("批量分析", lambda: routes._run_batch(["600519"], {"600519": "贵州茅台"}),
                             resources=("llm",), exclusive=False)
        _wait(lambda: jobs.last_run() is not None)  # done 后落库瞬间完成，等落库可见
        with get_db() as db:
            row = db.execute("SELECT * FROM job_runs ORDER BY id DESC LIMIT 1").fetchone()
        assert row["name"] == "批量分析" and row["status"] == "done"
        assert row["total"] == 1 and row["done"] == 1 and row["failed"] == 0
        assert "贵州茅台" not in (row["failures"] or "")
        lr = jobs.last_run()
        assert lr["done"] == 1 and lr["failures"] == []
        # /jobs/status 带上次批量结果（页面晚开可补看）
        assert client.get("/jobs/status").json()["last_run"]["name"] == "批量分析"

    def test_failures_persisted_with_human_reason(self, tmp_db, jobs_clean, monkeypatch):
        _mock_analyze(monkeypatch, fail_symbols={"600519"})
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        job_id = jobs.submit("批量分析", lambda: routes._run_batch(["600519"], {"600519": "贵州茅台"}),
                             resources=("llm",), exclusive=False)
        _wait(lambda: jobs.last_run() is not None)
        lr = jobs.last_run()
        assert lr["failed"] == 1
        assert lr["failures"][0]["reason"].startswith("接口限流")
        assert "接口返回" not in lr["failures"][0]["reason"]  # 原始异常不进失败清单

    def test_plain_task_not_recorded(self, tmp_db, jobs_clean):
        job_id = jobs.submit("analyze:600519", lambda: "ok", resources=("llm",))
        _wait(lambda: jobs.get(job_id)["status"] == "done")
        with get_db() as db:
            assert db.execute("SELECT COUNT(*) AS n FROM job_runs").fetchone()["n"] == 0

    def test_error_task_recorded_with_kind(self, tmp_db, jobs_clean):
        def boom():
            jobs.report(total=2, done=0, failed=0)
            raise RuntimeError("LLM 接口调用失败: The read operation timed out")

        job_id = jobs.submit("收盘日循环", boom, resources=("llm",))
        _wait(lambda: jobs.get(job_id)["status"] == "error")
        lr = jobs.last_run()
        assert lr["status"] == "error"
        assert lr["error_kind"].startswith("分析超时")


class TestErrorClassification:
    def test_categories(self):
        assert jobs.classify_error("接口返回 429: too many requests").startswith("接口限流")
        assert jobs.classify_error("LLM 接口调用失败: The read operation timed out").startswith("分析超时")
        assert jobs.classify_error("分析超时").startswith("分析超时")
        assert jobs.classify_error("贵州茅台 行情数据缺失").startswith("行情数据获取失败")
        assert jobs.classify_error("未配置 LLM API Key，请到「设置」页填写").startswith("模型未配置")
        assert jobs.classify_error("JSON 结构不合规: xx").startswith("分析失败")
        assert jobs.classify_error(None).startswith("分析失败")


# ---------------- DECISION-13 · C3 资源池排队 / 同名互斥 / 定时统一入口 ----------------

class TestResourcePools:
    def test_llm_pool_queues_not_rejects(self, tmp_db, jobs_clean, monkeypatch):
        monkeypatch.setenv("LLM_POOL_SIZE", "1")
        get_settings.cache_clear()
        try:
            gate = threading.Event()
            done_a, done_c = [], []
            id_a = jobs.submit("A", lambda: (gate.wait(5), done_a.append(1)), resources=("llm",))
            _wait(lambda: jobs.get(id_a)["status"] == "running")
            id_b = jobs.submit("批量分析", lambda: None, resources=("llm",), exclusive=False)
            _wait(lambda: jobs.get(id_b)["status"] == "queued" or jobs.get(id_b)["status"] == "running")
            id_c = jobs.submit("C", lambda: done_c.append(1), resources=("llm",))
            s = jobs.summary()
            names = {j["name"]: j for j in s["running"]}
            assert names["批量分析"]["status"] in ("queued", "running")
            assert names["C"]["status"] == "queued" and names["C"]["queue_ahead"] == 1
            gate.set()  # 释放 A → B 拿到池位
            _wait(lambda: jobs.get(id_b)["status"] == "done")
            _wait(lambda: jobs.get(id_c)["status"] == "done")
            assert done_a == [1] and done_c == [1]
        finally:
            get_settings.cache_clear()

    def test_quote_pool_independent_of_llm(self, tmp_db, jobs_clean, monkeypatch):
        monkeypatch.setenv("LLM_POOL_SIZE", "1")
        monkeypatch.setenv("QUOTE_POOL_SIZE", "1")
        get_settings.cache_clear()
        try:
            gate = threading.Event()
            id_a = jobs.submit("LLM精选", lambda: gate.wait(5), resources=("llm",))
            _wait(lambda: jobs.get(id_a)["status"] == "running")
            id_q = jobs.submit("抄底全市场扫描", lambda: None, resources=("quote",))
            _wait(lambda: jobs.get(id_q)["status"] == "done")  # quote 池独立，不被 llm 占用堵住
            gate.set()
            _wait(lambda: jobs.get(id_a)["status"] == "done")
        finally:
            get_settings.cache_clear()

    def test_same_name_mutex_still_rejects(self, tmp_db, jobs_clean):
        gate = threading.Event()
        id_a = jobs.submit("收盘日循环", lambda: gate.wait(5), resources=("llm",))
        try:
            assert jobs.find_running("收盘日循环") is not None
            assert jobs.submit("收盘日循环", lambda: None, resources=("llm",)) is None  # 同名仍互斥
        finally:
            gate.set()
            _wait(lambda: jobs.get(id_a)["status"] == "done")

    def test_pools_released_after_completion(self, tmp_db, jobs_clean):
        id_a = jobs.submit("t1", lambda: None, resources=("llm", "quote"))
        _wait(lambda: jobs.get(id_a)["status"] == "done")
        # 两池信号量均应已归还：非阻塞 acquire 成功
        for name in ("llm", "quote"):
            sem = jobs._pool(name)
            assert sem.acquire(blocking=False)
            sem.release()


class TestSymbolMutex:
    def test_acquire_release_owner(self, tmp_db, jobs_clean):
        assert jobs.try_acquire_symbol("600519", "批量分析")
        assert jobs.symbol_owner("600519") == "批量分析"
        assert not jobs.try_acquire_symbol("600519", "analyze:600519")
        jobs.release_symbol("600519", "analyze:600519")  # 非占用者不能释放
        assert jobs.symbol_owner("600519") == "批量分析"
        jobs.release_symbol("600519", "批量分析")
        assert jobs.symbol_owner("600519") is None

    def test_single_stock_route_rejects_when_batch_holds(self, tmp_db, jobs_clean, monkeypatch):
        _insert_symbol("600519")
        _mock_llm_key(monkeypatch)
        assert jobs.try_acquire_symbol("600519", "批量分析")
        try:
            r = client.post("/analyze/600519", follow_redirects=False)
            assert "正由「批量分析」分析" in _loc(r)  # L2C-3：文案带实际占用者
        finally:
            jobs.release_symbol("600519", "批量分析")


class TestUnifiedTaskEntry:
    """15:20 定时改走 jobs.submit，与手动 /run/daily 同稳定名互斥（堵缺口#6）。"""

    def test_after_close_submits_daily_cycle(self, tmp_db, monkeypatch):
        captured = {}
        monkeypatch.setattr(jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, fn=fn, kw=kw) or "job1")
        scheduler.after_close_job()
        assert captured["name"] == scheduler.DAILY_CYCLE_NAME == "收盘日循环"
        # DECISION-14：统一入口带 trigger 标记（partial 包装），定时=scheduled
        assert captured["fn"].func is scheduler.run_daily_cycle
        assert captured["fn"].args == ("scheduled",)
        assert captured["kw"]["resources"] == scheduler.DAILY_CYCLE_RESOURCES == ("llm", "quote")

    def test_after_close_skips_non_trade_date(self, tmp_db, monkeypatch):
        monkeypatch.setattr(trading_days, "is_trade_date", lambda d: False)
        called = []
        monkeypatch.setattr(jobs, "submit", lambda *a, **kw: called.append(a))
        scheduler.after_close_job()
        assert called == []

    def test_manual_run_daily_same_name_and_mutex(self, tmp_db, monkeypatch):
        captured = {}
        monkeypatch.setattr(routes.jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw) or "job1")
        r = client.post("/run/daily", follow_redirects=False)
        assert captured["name"] == scheduler.DAILY_CYCLE_NAME  # 与定时同名 → 天然互斥
        assert "收盘日循环" in _loc(r)
        monkeypatch.setattr(routes.jobs, "submit", lambda name, fn, **kw: None)
        r = client.post("/run/daily", follow_redirects=False)
        assert "已在进行中" in _loc(r)

    def test_scheduled_vs_manual_no_double_run(self, tmp_db, jobs_clean):
        """端到端：手动日循环在跑时，15:20 定时触发不再起第二个任务。"""
        gate = threading.Event()
        id_manual = jobs.submit(scheduler.DAILY_CYCLE_NAME, lambda: gate.wait(5),
                                resources=scheduler.DAILY_CYCLE_RESOURCES)
        try:
            _wait(lambda: jobs.get(id_manual)["status"] == "running")
            scheduler.after_close_job()  # 定时触发：同名互斥 → 跳过
            assert len(jobs._jobs) == 1
        finally:
            gate.set()
            _wait(lambda: jobs.get(id_manual)["status"] == "done")

    def test_bottom_scan_declares_quote_pool(self, tmp_db, monkeypatch):
        from starlette.requests import Request

        captured = {}
        monkeypatch.setattr(routes.jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw) or "job1")
        scope = {"type": "http", "method": "GET", "path": "/bottom", "scheme": "http",
                 "server": ("testserver", 80), "query_string": b"", "headers": []}
        routes.bottom_full_scan(Request(scope))
        assert captured["name"] == "抄底全市场扫描"
        assert captured["kw"] == {"resources": ("quote",)}

    def test_scheduled_bottom_scan_declares_quote_pool(self, tmp_db, monkeypatch):
        import stock_monitor.bottom as bottom_mod

        captured = {}
        monkeypatch.setattr(jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw) or "job1")
        monkeypatch.setattr(bottom_mod, "full_scan",
                            lambda: {"entered": 0, "transitions": 0, "exited": 0})
        scheduler.bottom_full_scan_job()
        assert captured["kw"] == {"resources": ("quote",)}

    def test_scan_analyze_stable_name_llm_pool(self, tmp_db, monkeypatch):
        """LLM精选稳定任务名（堵缺口#4：原名内嵌 n 可并发）+ llm 池声明。"""
        _mock_llm_key(monkeypatch)
        captured = {}
        monkeypatch.setattr(routes.jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw, fn=fn) or "job1")
        client.post("/scan/analyze", data={"n": "3"}, follow_redirects=False)
        assert captured["name"] == "LLM精选"
        assert captured["kw"] == {"resources": ("llm",)}


class TestDailyCycleProgress:
    """日循环逐只进度上报（DECISION-12）：经 jobs 线程跑时 summary 可见。"""

    def test_daily_cycle_reports_progress(self, tmp_db, jobs_clean, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _insert_symbol("000858", "五粮液")
        monkeypatch.setattr(analyzer, "analyze",
                            lambda symbol, **kw: {"id": 1, "symbol": symbol, "decision": "hold",
                                                  "confidence": 0.5, "name": symbol})
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        monkeypatch.setattr(engine_mod, "settle", lambda: {"filled": 0, "closed": 0, "skipped": 0})
        monkeypatch.setattr(evaluator_mod, "evaluate_pending", lambda: 0)
        monkeypatch.setattr(intraday, "evaluate_events_t1", lambda: 0)
        job_id = jobs.submit(scheduler.DAILY_CYCLE_NAME, scheduler.run_daily_cycle,
                             resources=scheduler.DAILY_CYCLE_RESOURCES)
        _wait(lambda: jobs.get(job_id)["status"] == "done")
        entry = next(j for j in jobs.summary()["recent_done"] if j["name"] == "收盘日循环")
        assert entry["progress"]["total"] == 2 and entry["progress"]["done"] == 2
        with get_db() as db:  # daily_cycle_at 心跳照常写（DECISION-5 不回归）
            raw = db.execute("SELECT value FROM settings WHERE key='daily_cycle_at'").fetchone()
        assert raw and "analyzed" in raw["value"]



# ---------------- L2C 修复回归（批次三评审：同股全堵 / BaseException / 截断 / 做T入池） ----------------

class TestDailyCycleSymbolMutex:
    """L2C-1：日循环逐只也登记同股互斥——日循环运行中提交单股不再可能同股双跑。"""

    def test_daily_cycle_skips_symbol_held_by_single_stock(self, tmp_db, jobs_clean, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _insert_symbol("000858", "五粮液")
        calls = []
        monkeypatch.setattr(analyzer, "analyze",
                            lambda symbol, **kw: (calls.append(symbol) or {
                                "id": 1, "symbol": symbol, "decision": "hold",
                                "confidence": 0.5, "name": symbol}))
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        monkeypatch.setattr(engine_mod, "settle", lambda: {"filled": 0, "closed": 0, "skipped": 0})
        monkeypatch.setattr(evaluator_mod, "evaluate_pending", lambda: 0)
        monkeypatch.setattr(intraday, "evaluate_events_t1", lambda: 0)
        assert jobs.try_acquire_symbol("600519", "单股分析")  # 模拟单股分析正在跑 600519
        try:
            results = scheduler.run_daily_cycle()
        finally:
            jobs.release_symbol("600519", "单股分析")
        assert calls == ["000858"]  # 同股不双跑
        assert results["errors"] == 1 and results["analyzed"] == 1
        assert jobs.symbol_owner("600519") is None  # finally 必释放


class TestScanTopSymbolMutex:
    """L2C-1：精选逐只也登记同股互斥。"""

    def _mock_market_scan(self, monkeypatch):
        from stock_monitor import scanner

        monkeypatch.setattr(scanner, "market_scan", lambda: {"styles": [
            {"style": "momentum", "label": "题材动量", "candidates": [
                {"symbol": "600519", "name": "贵州茅台", "style_label": "题材动量"},
                {"symbol": "000858", "name": "五粮液", "style_label": "题材动量"},
            ]},
        ]})
        return scanner

    def test_analyze_top_skips_symbol_held_by_daily_cycle(self, tmp_db, jobs_clean, monkeypatch):
        scanner = self._mock_market_scan(monkeypatch)
        calls = []
        monkeypatch.setattr(analyzer, "analyze",  # scanner.analyze_top 函数内惰性导入，patch 模块本体
                            lambda symbol, strategy_version="v1", **kw: (calls.append(symbol) or {
                                "id": 1, "symbol": symbol, "name": symbol,
                                "decision": "hold", "confidence": 0.5}))
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        assert jobs.try_acquire_symbol("600519", "收盘日循环")  # 日循环正在跑 600519
        try:
            results = scanner.analyze_top(5)
        finally:
            jobs.release_symbol("600519", "收盘日循环")
        assert calls == ["000858"]
        assert results["errors"] == 1 and results["analyzed"] == 1
        assert jobs.symbol_owner("600519") is None


class TestBottomAnalyzeSymbolMutex:
    """L2C-1：抄底评估入口也受同股互斥保护。"""

    def test_route_rejects_when_symbol_held(self, tmp_db, jobs_clean, monkeypatch):
        from starlette.requests import Request

        _mock_llm_key(monkeypatch)
        with get_db() as db:
            db.execute("INSERT INTO bottom_watchlist (symbol, name, status, first_seen, last_seen, updated_at) "
                       "VALUES ('600519', '贵州茅台', 'falling', datetime('now','localtime'), "
                       "datetime('now','localtime'), datetime('now','localtime'))")
        assert jobs.try_acquire_symbol("600519", "收盘日循环")
        try:
            scope = {"type": "http", "method": "GET", "path": "/bottom", "scheme": "http",
                     "server": ("testserver", 80), "query_string": b"", "headers": []}
            resp = routes.bottom_analyze("600519", Request(scope))
            assert "正由「收盘日循环」分析" in _loc(resp)
        finally:
            jobs.release_symbol("600519", "收盘日循环")


class TestBaseExceptionFallback:
    """L2C-4：BaseException 不留永久 running/同名锁死，资源池照常归还。"""

    def test_systemexit_marks_error_and_releases(self, tmp_db, jobs_clean):
        def boom():
            raise SystemExit("boom")

        job_id = jobs.submit("t-boom", boom, resources=("llm",))
        _wait(lambda: jobs.get(job_id)["status"] == "error")
        info = jobs.get(job_id)
        assert "SystemExit" in info["error"]
        assert jobs.find_running("t-boom") is None  # 同名可再提交（无永久锁死）
        sem = jobs._pool("llm")
        assert sem.acquire(blocking=False)  # 信号量已归还
        sem.release()


class TestFailureTrim:
    """L2C-7：失败清单落库/下发上限 20 条 + 「其余 N 条略」。"""

    def test_trim_in_persistence_and_summary(self, tmp_db, jobs_clean):
        fails = [{"symbol": str(600000 + i), "name": f"股{i}", "reason": "分析失败（模型或服务异常）"}
                 for i in range(25)]

        def task():
            jobs.report(total=25, done=0, failed=25, failures=fails)
            return "批量分析完成：成功 0 · 失败 25"

        job_id = jobs.submit("批量分析", task, resources=("llm",), exclusive=False)
        _wait(lambda: jobs.last_run() is not None)
        lr = jobs.last_run()
        assert len(lr["failures"]) == 21  # 20 条 + 1 条汇总
        assert lr["failures"][-1]["reason"] == "其余 5 条略"
        assert lr["failed"] == 25  # 计数不截断，只有清单截断
        # summary 下发同样截断（recent_done 供 toast，另限 10 条防刷屏；运行中任务下发 21）
        entry = next(j for j in jobs.summary()["recent_done"] if j["name"] == "批量分析")
        assert len(entry["progress"]["failures"]) == 10

    def test_no_trim_under_limit(self, tmp_db, jobs_clean):
        def task():
            jobs.report(total=2, done=0, failed=2,
                        failures=[{"symbol": "a", "name": "a", "reason": "x"},
                                  {"symbol": "b", "name": "b", "reason": "y"}])
            return "ok"

        job_id = jobs.submit("批量分析", task, resources=("llm",), exclusive=False)
        _wait(lambda: jobs.last_run() is not None)
        assert len(jobs.last_run()["failures"]) == 2  # 不补"其余"行


class TestConflictClassification:
    """L2C-5：同股占用冲突单独归类，不再落"模型异常"。"""

    def test_conflict_classified(self):
        label = jobs.classify_error("同股分析冲突：600519 正由「批量分析」分析")
        assert label.startswith("任务冲突")
        assert "模型" not in label

    def test_single_stock_task_error_classified_conflict(self, tmp_db, jobs_clean):
        def task():
            raise RuntimeError("同股分析冲突：600519 正由「批量分析」分析")

        job_id = jobs.submit("analyze:600519", task, resources=("llm",))
        _wait(lambda: jobs.get(job_id)["status"] == "error")
        entry = next(j for j in jobs.summary()["recent_done"] if j["name"] == "analyze:600519")
        assert entry["error_kind"].startswith("任务冲突")


class TestIntradayLlmSlot:
    """L2C-6：做T计划生成/事件确认的 LLM 调用段纳入全局 llm 池。"""

    def test_review_plan_holds_llm_slot_during_call(self, tmp_db, jobs_clean, monkeypatch):
        captured = []

        def probe(system, user, temperature=0.2):
            sem = jobs._pool("llm")
            captured.append(sem._value)  # 调用发生时 llm 池已被占用 1 个位
            raise ValueError("probe")  # 走降级路径即可，不需要真解析

        monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "k"})  # 过早退守卫
        monkeypatch.setattr(analyzer, "chat_llm", probe)
        plan = {"symbol": "600519", "cost": 45.0, "prev_close": 44.0, "anchor": 44.5,
                "atr_pct": 2.5, "prev_amplitude": 2.0, "low": 43.5, "high": 45.5, "stop": 43.0}
        intraday.review_plan(plan, hist=None)
        assert captured == [1]  # 池大小 2，槽内值=1（已在槽内）
        assert jobs._pool("llm")._value == 2  # 调用结束槽已归还

    def test_source_wraps_both_llm_calls(self):
        """护栏：review_plan 与 confirm_event 两处 chat_llm 都包在 _jobs_slot 内。"""
        src = (Path(__file__).parents[1] / "src/stock_monitor/intraday.py").read_text()
        assert src.count("with _jobs_slot():") == 2
        for line in src.splitlines():
            if "reply = analyzer.chat_llm(" in line:
                assert "_jobs_slot" not in line  # chat_llm 行本身在 with 块内（缩进）

    def test_base_html_grays_daily_cycle(self):
        """L2C-1 顺手：收盘日循环/精选运行中同样置灰分析入口。"""
        src = (TPL_DIR / "base.html").read_text()
        assert 'j.name === "收盘日循环"' in src and 'j.name === "LLM精选"' in src


class TestBatchBoundaryNote:
    """L4C-8：提交 msg 与完成结果明示「本批不含结算复盘」与收盘全流程入口。"""

    def test_note_in_submit_msg_and_result(self, tmp_db, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _mock_llm_key(monkeypatch)
        monkeypatch.setattr(routes.jobs, "submit", lambda name, fn, **kw: "job1")
        r = _post_batch("600519")
        assert "本批不含结算复盘" in _loc(r) and "跑一轮" in _loc(r)  # 提交即告知
        monkeypatch.setattr(routes.analyzer, "analyze", lambda s, **kw: {
            "id": 1, "symbol": s, "name": s, "decision": "hold", "confidence": 0.5})
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        text = routes._run_batch(["600519"], {"600519": "贵州茅台"})
        assert "本批不含结算复盘" in text and "15:20 日循环" in text  # 完成 toast/last_run 同句


class TestQueuedBatchReject:
    """L4C-5：同名批量已有排队时再提交拒绝（第一个排队可以，防连点堆积串行长队）。"""

    def test_second_queued_submit_rejected(self, tmp_db, jobs_clean, monkeypatch):
        _insert_symbol("600519", "贵州茅台")
        _mock_llm_key(monkeypatch)
        monkeypatch.setattr(analyzer, "analyze", lambda s, **kw: {
            "id": 1, "symbol": s, "name": s, "decision": "hold", "confidence": 0.5})
        monkeypatch.setattr(engine_mod, "handle_decision", lambda record, **kw: None)
        jobs._pools["llm"] = threading.BoundedSemaphore(1)  # 池=1：一个批量即占满
        jobs._pool_sizes["llm"] = 1
        held = jobs._pool("llm")
        held.acquire()  # 占满 llm 池 → 首个批量只能排队
        try:
            r1 = _post_batch("600519")
            assert "已提交批量分析" in _loc(r1)  # 第一个排队：不拒绝
            assert jobs.count_queued("批量分析") == 1
            r2 = _post_batch("600519")
            assert "已有批量任务排队中" in _loc(r2)  # 排队≥1 再提交拒绝
        finally:
            held.release()
        job = jobs.find_running("批量分析")
        _wait(lambda: (jobs.get(job["id"]) or {}).get("status") == "done")
        r3 = _post_batch("600519")  # 开跑后可再次提交（拒绝只针对排队堆积）
        assert "已提交批量分析" in _loc(r3)
        _wait(lambda: jobs.find_running("批量分析") is None)  # mock 秒完成，收尾不留线程

# ---------------- 前端护栏（模板结构，防渲染回归） ----------------

class TestTemplateGuards:
    def test_base_jobs_bar_renders_progress_and_queue(self):
        src = (TPL_DIR / "base.html").read_text()
        assert 'p.done || 0) + "/" + (p.total || 0)' in src      # 3/8
        assert "当前：" in src and "失败 " in src                  # 当前：贵州茅台 · 失败 1
        assert "queue_ahead" in src and "排队中" in src            # 排队位次（DECISION-13）
        assert "error_kind" in src                                # 失败人话分类
        assert "renderLastRun" in src and "上次批量/日循环" in src  # 落库补看入口
        assert "mouseenter" in src                                # toast 悬停暂停
        assert "input:not([type=checkbox])" in src                # 勾选不触发填表保护

    def test_dashboard_batch_controls(self):
        src = (TPL_DIR / "dashboard.html").read_text()
        assert 'class="batch-check"' in src and 'id="check-all"' in src
        assert "recalcBatch" in src and "batchCount" in src
        assert "元（估算）" in src and "单只 30~90 秒" in src
        assert "js-analyze" in src and "js-batch" in src          # 运行中置灰的挂钩
        assert 'colspan="10"' in src

    def test_review_run_daily_aligned(self):
        src = (TPL_DIR / "review.html").read_text()
        assert "跑一轮：全量分析→结算→复盘" in src
        assert src.index("/run/daily") > src.index("</h2>")  # 按钮不在标题行内
