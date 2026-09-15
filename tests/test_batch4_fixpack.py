"""批次四收尾微修包测试（L2D-1 今日要点账户/版本口径收口 + L4B-10 /bottom 冷启动不阻塞）。

全离线 mock；并发行为用真实线程 + Event 控制时序。
"""
import threading
import time
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer, bottom, cache, trading_days
from stock_monitor.analyzer import DEFAULT_VERSION_KEY
from stock_monitor.db import get_db, set_setting, today
from stock_monitor.main import app
from stock_monitor.web import routes

client = TestClient(app)  # 不进 with：不触发 lifespan


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setattr(trading_days, "is_trade_date", lambda d: True)
    monkeypatch.setattr(routes, "_warm_async", lambda symbols=None: None)
    routes.cache._cache.clear()
    yield
    routes.cache._cache.clear()


@pytest.fixture(autouse=True)
def _bh_reset():
    """心跳单飞标志复位（跨测试隔离）。"""
    routes._bh_active = False
    yield
    routes._bh_active = False


def _fake_request():
    from starlette.requests import Request

    scope = {"type": "http", "method": "GET", "path": "/bottom", "scheme": "http",
             "server": ("testserver", 80), "query_string": b"", "headers": []}
    return Request(scope)


def _insert_analysis(symbol="600519", decision="buy", version=None, created=None):
    """插一条今日决策（version=None 取当前默认版本）。"""
    v = version or analyzer.default_version()
    with get_db() as db:
        db.execute(
            """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                     strategy_version, snapshot, created_at)
               VALUES (?, ?, ?, 0.7, '[]', '[]', 's', ?, '{}', ?)""",
            (symbol, symbol, decision, v, created or f"{today()} 15:30:00"))


def _insert_trade(account="default", symbol="600519", status="pending_entry"):
    """插一笔当日模拟交易（account 列：DECISION-17 版本隔离账户）。"""
    with get_db() as db:
        db.execute(
            """INSERT INTO sim_trades (symbol, name, quantity, status, target_amount,
                                       strategy_version, account, created_at)
               VALUES (?, ?, 0, ?, 100000, ?, ?, datetime('now','localtime'))""",
            (symbol, symbol, status, account.replace("default", "v1") if account != "default" else "v1",
             account))


# ---------------- L2D-1：今日要点账户/版本口径收口 ----------------

class TestBriefAccountScope:
    def test_trial_pending_does_not_promise_fill(self, tmp_db, monkeypatch):
        """v2 试跑登记 pending + default buy 被拒同日 → 空仓解释不得承诺「已登记」。"""
        _insert_analysis("600519", decision="buy")          # default 版本 buy（被模拟盘拒绝）
        _insert_trade(account="v2", status="pending_entry")  # 试跑账户今日登记了待成交
        brief = routes._today_brief(now_dt=datetime.now().replace(hour=20, minute=0))
        assert brief["n_buy"] == 1
        note = brief["empty_note"] or ""
        assert "均未进入模拟盘" in note
        assert "已登记" not in note  # L2D-1：试跑账户的 pending 不得冒充正式账户承诺

    def test_default_pending_still_promised(self, tmp_db):
        """default 账户今日真有 pending → 空仓解释照常承诺「已登记待成交」。"""
        _insert_analysis("600519", decision="buy")
        _insert_trade(account="default", status="pending_entry")
        brief = routes._today_brief(now_dt=datetime.now().replace(hour=20, minute=0))
        assert "已登记，待下一交易日开盘价成交" in (brief["empty_note"] or "")

    def test_today_decisions_exclude_trial_and_bottom(self, tmp_db):
        """今日新决策只计默认版本：试跑（v2）/抄底评估（bottom）决策不混入。"""
        _insert_analysis("600519", decision="buy")            # 默认版本
        _insert_analysis("000858", decision="hold", version="v2")   # 试跑版本
        _insert_analysis("300750", decision="buy", version="bottom")  # 抄底评估
        brief = routes._today_brief(now_dt=datetime.now().replace(hour=20, minute=0))
        assert brief["n_today"] == 1
        assert brief["n_buy"] == 1 and brief["buys"][0]["symbol"] == "600519"

    def test_today_decisions_follow_default_version(self, tmp_db, tmp_path, monkeypatch):
        """默认版本人工切换后，今日要点跟随新默认版本（与门槛行同口径）。"""
        strategy_dir = tmp_path / "strategy"
        strategy_dir.mkdir()
        (strategy_dir / "v1.md").write_text("v1", encoding="utf-8")
        (strategy_dir / "v2.md").write_text("v2", encoding="utf-8")
        monkeypatch.setattr(analyzer, "STRATEGY_DIR", strategy_dir)
        set_setting(DEFAULT_VERSION_KEY, "v2")
        _insert_analysis("600519", decision="hold", version="v1")  # 旧版本今日决策
        _insert_analysis("000858", decision="buy", version="v2")   # 新默认版本今日决策
        brief = routes._today_brief(now_dt=datetime.now().replace(hour=20, minute=0))
        assert brief["n_today"] == 1 and brief["n_buy"] == 1
        assert brief["buys"][0]["symbol"] == "000858"

    def test_trial_decisions_visible_in_analyses_page(self, tmp_db):
        """护栏：试跑决策只是不进看板今日要点，决策记录页仍可见（不丢数据）。"""
        _insert_analysis("000858", decision="hold", version="v2")
        html = client.get("/analyses").text
        assert "000858" in html


# ---------------- L4B-10：/bottom 冷启动不阻塞 ----------------

def _seed_bottom():
    with get_db() as db:
        db.execute(
            """INSERT INTO bottom_watchlist (symbol, name, status, first_seen, last_seen, stats, updated_at)
               VALUES ('600001', '甲', 'falling', '2026-09-01', '2026-09-15', '{}', '2026-09-15 10:00:00')""")


def _bottom_ctx():
    resp = routes.bottom(_fake_request())
    assert resp.status_code == 200
    return resp.context


def _wait(predicate, timeout=5.0, step=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(step)
    raise AssertionError("等待超时")


class TestBottomColdStart:
    def test_cold_start_returns_immediately_with_stale_rows(self, tmp_db, monkeypatch):
        """冷缓存：首请求不被 12~19s 心跳阻塞，先出 stale 数据 + 后台刷新态。"""
        monkeypatch.setattr(routes, "_in_pytest", lambda: False)  # 本例验证线程机制本身（R-1 守卫默认跳过）
        cache.invalidate("bottom:watch")
        _seed_bottom()
        gate = threading.Event()
        calls = {"n": 0}

        def slow_heartbeat():
            calls["n"] += 1
            gate.wait(5)
            return {"members": 1, "refreshed": 1, "failed": 0, "transitions": 0, "exited": 0}

        monkeypatch.setattr(bottom, "cache_ttl", lambda: 300)
        monkeypatch.setattr(bottom, "refresh_members", slow_heartbeat)
        monkeypatch.setattr(bottom, "board_map", lambda: {})
        t0 = time.time()
        ctx = _bottom_ctx()
        elapsed = time.time() - t0
        assert elapsed < 2.0, f"首请求被心跳阻塞 {elapsed:.1f}s"
        assert ctx["refreshing"] is True          # 后台刷新态（页面出提示条+轮询换新）
        assert ctx["refresh"] is None
        assert ctx["rows"][0]["symbol"] == "600001"  # stale 数据照常渲染
        _wait(lambda: calls["n"] == 1)            # 后台心跳线程已被触发
        gate.set()
        _wait(lambda: routes._bh_active is False)  # 线程收尾复位（不残留单飞锁）

    def test_warm_cache_renders_counts_without_retrigger(self, tmp_db, monkeypatch):
        """缓存热（TTL 内）：照旧渲染心跳计数，不触发后台线程。"""
        counts = {"members": 1, "refreshed": 1, "failed": 0, "transitions": 0, "exited": 0}
        routes.cache._cache["bottom:watch"] = (time.monotonic(), 300, counts)
        _seed_bottom()
        monkeypatch.setattr(bottom, "board_map", lambda: {})
        calls = {"n": 0}
        monkeypatch.setattr(bottom, "refresh_members",
                            lambda: calls.update(n=calls["n"] + 1) or counts)
        ctx = _bottom_ctx()
        assert ctx["refreshing"] is False
        assert ctx["refresh"] == counts
        assert calls["n"] == 0  # TTL 内不重跑

    def test_heartbeat_single_flight(self, tmp_db, monkeypatch):
        """单飞：同一时刻仅一个心跳线程（重复调用被 _bh_active 挡回）。"""
        monkeypatch.setattr(routes, "_in_pytest", lambda: False)  # 本例验证线程机制本身（R-1 守卫默认跳过）
        gate = threading.Event()
        calls = {"n": 0}

        def slow():
            calls["n"] += 1
            gate.wait(5)
            return {"members": 0}

        monkeypatch.setattr(bottom, "cache_ttl", lambda: 300)
        monkeypatch.setattr(bottom, "refresh_members", slow)
        routes._bottom_heartbeat_async()
        routes._bottom_heartbeat_async()  # 第二次：单飞挡回
        _wait(lambda: calls["n"] == 1)
        gate.set()
        _wait(lambda: routes._bh_active is False)

    def test_heartbeat_skipped_under_pytest(self, tmp_db, monkeypatch):
        """R-1 守卫：pytest 进程内（PYTEST_CURRENT_TEST 在场）不起心跳后台线程。

        回归实测：无守卫时 daemon 线程会在测试进程内真跑 refresh_members——绕过
        tmp_db 隔离真拉 600+ 只K并 UPDATE 共享 bottom_watchlist 全表。守卫生效的
        判据：单飞位不置位 + mock 的 refresh_members 延迟等待后仍零调用。
        """
        calls = {"n": 0}
        monkeypatch.setattr(bottom, "cache_ttl", lambda: 300)
        monkeypatch.setattr(bottom, "refresh_members",
                            lambda: calls.update(n=calls["n"] + 1) or {"members": 0})
        cache.invalidate("bottom:watch")  # 缓存必 miss：守卫前该状态必然起线程
        assert routes._in_pytest() is True  # pytest 自动设置且进程存续期常驻
        routes._bottom_heartbeat_async()
        assert routes._bh_active is False           # 未起线程：单飞位未置位
        time.sleep(0.2)                             # 给假想线程窗口：确非延迟执行
        assert calls["n"] == 0                      # refresh_members 零调用（共享库零写入）

    def test_template_guardrails(self):
        """T4 同款护栏：换新走 fetch 解析 + whenIdle，不整页导航；懒加载绑定可重入。"""
        from pathlib import Path

        tpl = (Path(__file__).parents[1] / "src/stock_monitor/web/templates/bottom.html").read_text()
        assert "bottom-refresh-bar" in tpl and "bottom-main" in tpl
        assert "whenIdle" in tpl and "initGroupLazyLoad" in tpl
        assert "location.reload" not in tpl
