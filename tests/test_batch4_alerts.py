"""复盘异常检测、冷却去重与提醒展示。"""
import json
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from stock_monitor import alerts, trading_days
from stock_monitor.db import get_db, today
from stock_monitor.main import app
from stock_monitor.web import routes

client = TestClient(app)  # 不进 with：不触发 lifespan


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
def clean_alerts():
    """settings 冷却标记清理（alerts 表在 tmp_db 内天然隔离）。"""
    from stock_monitor.db import get_setting, set_setting

    yield
    if get_setting("anomaly_alert_at") is not None:
        set_setting("anomaly_alert_at", None)


class TestRecordAlert:
    def test_dedup_key_unique(self, tmp_db):
        assert alerts.record_alert("anomaly", "t1", "x", symbol="600519",
                                   dedup_key="k:1") is True
        assert alerts.record_alert("anomaly", "t2", "y", symbol="600519",
                                   dedup_key="k:1") is False  # 同事件不重复发
        assert len(alerts.today_alerts()) == 1

    def test_today_alerts_empty_on_error(self, tmp_db, monkeypatch):
        monkeypatch.setattr(alerts, "get_db", lambda: (_ for _ in ()).throw(RuntimeError("x")))
        assert alerts.today_alerts() == []  # 表异常降级为空，不炸轮询接口


def _insert_buy_with_t5(symbol, version, created_date, t5):
    """造一条 buy 决策 + T+5 结果（命中率信号的数据底座）。"""
    with get_db() as db:
        cur = db.execute(
            """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                     strategy_version, snapshot, created_at)
               VALUES (?, ?, 'buy', 0.7, '[]', '[]', 's', ?, '{}', ?)""",
            (symbol, symbol, version, f"{created_date} 15:30:00"))
        aid = cur.lastrowid
        db.execute(
            """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close, t5_pct,
                                              updated_at)
               VALUES (?, ?, 'buy', 10.0, ?, datetime('now','localtime'))""",
            (aid, symbol, t5))


class TestHitRateDrop:
    def test_fires_when_drop_ge_10pp(self, tmp_db, clean_alerts):
        t = datetime.strptime(today(), "%Y-%m-%d")

        def d_ago(n):
            return (t - timedelta(days=n + 7)).strftime("%Y-%m-%d")

        # 前一周（13~7 天前）：5 条 buy 全中（100%）；本周（6 天内）：3 条全亏（0%）→ 跌 100pp
        for i in range(5):
            _insert_buy_with_t5(f"6000{i}", "v1", d_ago(13 - i if i < 6 else 8), 5.0)
        for i in range(3):
            _insert_buy_with_t5(f"6001{i}", "v1", d_ago(i), -4.0)
        fired = alerts.check_hit_rate_drop()
        assert len(fired) == 1 and "综合研判 T+5" in fired[0] and "命中率" in fired[0]

    def test_silent_when_samples_insufficient(self, tmp_db, clean_alerts):
        t = datetime.strptime(today(), "%Y-%m-%d")

        def d_ago(n):
            return (t - timedelta(days=n + 7)).strftime("%Y-%m-%d")

        # 前一周仅 2 条样本（<3）：静默
        for i in range(2):
            _insert_buy_with_t5(f"6000{i}", "v1", d_ago(10), 5.0)
        for i in range(3):
            _insert_buy_with_t5(f"6001{i}", "v1", d_ago(i), -4.0)
        assert alerts.check_hit_rate_drop() == []

    def test_mock_version_excluded(self, tmp_db, clean_alerts):
        t = datetime.strptime(today(), "%Y-%m-%d")

        def d_ago(n):
            return (t - timedelta(days=n + 7)).strftime("%Y-%m-%d")

        for i in range(3):
            _insert_buy_with_t5(f"6000{i}", "mock", d_ago(10), 5.0)
        for i in range(3):
            _insert_buy_with_t5(f"6001{i}", "mock", d_ago(i), -4.0)
        assert alerts.check_hit_rate_drop() == []  # mock 不参与（口径同 DECISION-1）


class TestRunAnomalyChecks:
    def test_fires_and_cooldowns(self, tmp_db, monkeypatch, clean_alerts):
        """触发即入提醒区；冷却期内同信号不重发（防刷屏）。"""
        monkeypatch.setattr(alerts, "check_hit_rate_drop", lambda day: ["命中率下滑"])
        fired = alerts.run_anomaly_checks()
        assert fired == ["命中率下滑"]
        assert len(alerts.today_alerts()) == 1
        # 同日重跑（日循环/手动评估重复触发）：冷却 + dedup 双保险，不重发
        assert alerts.run_anomaly_checks() == []
        assert len(alerts.today_alerts()) == 1

    def test_cooldown_window_expires(self, tmp_db, clean_alerts):
        from stock_monitor.db import dumps, set_setting

        t = datetime.strptime(today(), "%Y-%m-%d")
        old = (t - timedelta(days=8)).strftime("%Y-%m-%d")
        set_setting("anomaly_alert_at", dumps({"other": old}))
        # 冷却已过（8 天 ≥ 7 天）：即便无新数据也不会误发（无触发则本就无信号）
        assert alerts._cooldown_ok("other", today()) is True
        recent = (t - timedelta(days=3)).strftime("%Y-%m-%d")
        set_setting("anomaly_alert_at", dumps({"other": recent}))
        assert alerts._cooldown_ok("other", today()) is False  # 3 天 < 7 天：压制
        assert alerts._cooldown_ok("hit_drop", today()) is True    # 不同信号独立冷却


# ---------------- 提醒区通道（routes + 模板渲染） ----------------

class TestAlertChannel:
    def test_strategy_alerts_reach_summary_and_feed(self, tmp_db, monkeypatch):
        from stock_monitor.web import home
        monkeypatch.setattr(home.live, "read", lambda *a: (None, "failed"))
        alerts.record_alert("anomaly", "策略异常", "命中率回落 12 个百分点", dedup_key="k:route")
        data = json.loads(routes.intraday_events().body)
        assert data["alerts"][0]["kind"] == "anomaly"
        assert "events" in data and "time" in data
        html = client.get("/").text
        assert "命中率回落 12 个百分点" in html
