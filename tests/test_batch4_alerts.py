"""批次四第一段·DECISION-15 测试（B2 盘中时效：D6 盘中即时虚拟平仓 / 止损临近警报 /
异常信号判定与冷却 / 提醒区渲染），全离线 mock。

单测硬覆盖（任务书）：触发价精确性（≤ 边界）、当日已平不重复、现金一致性、与 settle 幂等。
"""
import json
from datetime import datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_monitor import alerts, scheduler, trading_days
from stock_monitor.config import get_settings
from stock_monitor.db import get_db, today
from stock_monitor.main import app
from stock_monitor.paper import engine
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


def _open_trade(symbol="600519", name="贵州茅台", entry=10.0, qty=1000, stop_pct=0.08,
                last=None, version="v1", account="default"):
    """造一笔 open 持仓（entry=10、stop_pct=8% → 止损价 9.2）。返回 trade id。"""
    with get_db() as db:
        cur = db.execute(
            """INSERT INTO sim_trades (symbol, name, quantity, status, entry_price, entry_date,
                                       last_price, stop_pct, target_amount, strategy_version,
                                       account, created_at)
               VALUES (?, ?, ?, 'open', ?, ?, ?, ?, 100000, ?, ?, datetime('now','localtime'))""",
            (symbol, name, qty, entry, today(), last or entry, stop_pct, version, account))
        return cur.lastrowid


def _cash() -> float:
    with get_db() as db:
        return db.execute("SELECT cash FROM sim_account WHERE id=1").fetchone()[0]


def _trade(trade_id: int) -> dict:
    with get_db() as db:
        row = db.execute("SELECT * FROM sim_trades WHERE id=?", (trade_id,)).fetchone()
    return dict(row)


# ---------------- D6 盘中即时虚拟平仓（engine.intraday_stop_exit） ----------------

class TestIntradayStopExit:
    def test_closes_at_given_price_and_settles_cash(self, tmp_db):
        tid = _open_trade(entry=10.0, qty=1000, stop_pct=0.08)  # 止损价 9.2
        before = _cash()
        r = engine.intraday_stop_exit("600519", 9.15, exit_time=f"{today()} 10:30:00")
        assert r == {"symbol": "600519", "closed": 1, "exit_price": 9.15, "pnl": -850.0}
        t = _trade(tid)
        assert t["status"] == "closed"
        assert t["exit_reason"] == "intraday_stop"
        assert t["exit_price"] == 9.15 and t["exit_date"] == today()
        assert t["pnl"] == -850.0
        # 现金一致性：恰好回补 数量 × 平仓价
        assert round(_cash() - before, 2) == round(1000 * 9.15, 2)

    def test_no_open_position_returns_none(self, tmp_db):
        assert engine.intraday_stop_exit("600519", 9.0) is None  # 无持仓

    def test_second_call_same_day_no_double_close(self, tmp_db):
        """当日已平不重复（与日终 settle 幂等的前提）。"""
        tid = _open_trade()
        assert engine.intraday_stop_exit("600519", 9.1) is not None
        before = _cash()
        assert engine.intraday_stop_exit("600519", 9.0) is None  # 已 closed：查不到 open
        t = _trade(tid)
        assert t["exit_price"] == 9.1  # 首次平仓价不被二次覆盖
        assert _cash() == before

    def test_settle_skips_intraday_closed(self, tmp_db, monkeypatch):
        """与日终 settle 幂等：盘中已平的持仓 settle 不再处理（不再平仓/不动现金）。"""
        tid = _open_trade(entry=10.0, qty=1000, stop_pct=0.08)
        engine.intraday_stop_exit("600519", 9.1)
        before = _cash()
        # settle 拉日K mock：即使收盘价远低于止损价，也已无 open 可平
        monkeypatch.setattr(engine, "_latest_bar",
                            lambda symbol, as_of=None: {"date": today(), "open": 9.0, "close": 8.8})
        summary = engine.settle()
        assert summary["closed"] == 0
        assert _trade(tid)["exit_reason"] == "intraday_stop"  # 平仓原因不被覆盖
        assert _cash() == before

    def test_stop_price_of_atr_and_fallback(self, tmp_db):
        assert engine.stop_price_of({"entry_price": 10.0, "stop_pct": 0.08}) == pytest.approx(9.2)
        # 旧行无 stop_pct：回退全局 stop_loss（默认 -8%）
        pct = -get_settings().stop_loss
        assert engine.stop_price_of({"entry_price": 10.0, "stop_pct": None}) == pytest.approx(
            10.0 * (1 - pct))
        assert engine.stop_price_of({"entry_price": None, "stop_pct": 0.08}) is None

    def test_multi_lot_all_closed(self, tmp_db):
        """同股多笔 open 全平（与 handle_decision avoid 同语义）。"""
        _open_trade(symbol="000858", name="五粮液", entry=20.0, qty=500)
        _open_trade(symbol="000858", name="五粮液", entry=21.0, qty=500)
        r = engine.intraday_stop_exit("000858", 19.0)
        assert r["closed"] == 2


# ---------------- 止损盯价（engine.check_stops：边界/临近/去重） ----------------

class TestCheckStops:
    def test_boundary_price_equals_stop_triggers_exit(self, tmp_db):
        """触发价精确性：现价 == 止损价即触发（≤ 边界，与日终 settle 一致）。"""
        tid = _open_trade(entry=10.0, qty=1000, stop_pct=0.08)  # 止损价 9.2
        out = engine.check_stops({"600519": {"price": 9.2}})
        assert out == [{"symbol": "600519", "action": "stop_exit", "price": 9.2}]
        assert _trade(tid)["status"] == "closed"
        # 平仓提醒已入提醒中心
        kinds = [a["kind"] for a in alerts.today_alerts()]
        assert kinds == ["stop_exit"]

    def test_above_stop_no_action(self, tmp_db):
        _open_trade(entry=10.0, qty=1000, stop_pct=0.08)
        out = engine.check_stops({"600519": {"price": 9.2 * 1.02}})  # 距止损 2% > 1.5%
        assert out == []
        assert alerts.today_alerts() == []

    def test_near_stop_records_alert_once(self, tmp_db):
        """距止损 ≤1.5% 出临近警报；同持仓同日只 1 条（dedup）。"""
        tid = _open_trade(entry=10.0, qty=1000, stop_pct=0.08)
        out = engine.check_stops({"600519": {"price": 9.2 * 1.01}})  # 距止损 1%
        assert out == [{"symbol": "600519", "action": "stop_near", "price": pytest.approx(9.292)}]
        assert len(alerts.today_alerts()) == 1
        # 边界：恰 1.5% 也算临近（≤）
        engine.check_stops({"600519": {"price": 9.2 * 1.015}})
        assert len(alerts.today_alerts()) == 1  # 去重生效
        # 超出阈值（重置持仓状态不需要——持仓仍 open，换只股验证）
        _open_trade(symbol="000858", name="五粮液", entry=20.0, qty=500)
        engine.check_stops({"000858": {"price": 20.0 * (1 - 0.08) * 1.5}})
        assert len(alerts.today_alerts()) == 1  # 距止损 50%：不提醒

    def test_exit_after_near_alert(self, tmp_db):
        """临近警报后真破位：照常平仓 + 平仓警报（两类互不去重）。"""
        _open_trade(entry=10.0, qty=1000, stop_pct=0.08)
        engine.check_stops({"600519": {"price": 9.25}})
        engine.check_stops({"600519": {"price": 9.0}})
        kinds = sorted(a["kind"] for a in alerts.today_alerts())
        assert kinds == ["stop_exit", "stop_near"]

    def test_near_alert_labels_trial_account(self, tmp_db):
        """L4D-2：双账户同股时临近警报带「（试跑账户 vN）」标注；default 不加（常态简洁）。"""
        _open_trade(entry=10.0, qty=1000, stop_pct=0.08, account="default")       # 止损价 9.2
        _open_trade(symbol="000858", name="五粮液", entry=20.0, qty=500,
                    stop_pct=0.08, account="v2")                                   # 止损价 18.4
        engine.check_stops({"600519": {"price": 9.29},             # 两者均临止损
                            "000858": {"price": 18.4 * 1.01}})
        rows = {a["symbol"]: a for a in alerts.today_alerts()}
        assert "（试跑账户 v2）" in rows["000858"]["title"]
        assert "（试跑账户 v2）" in rows["000858"]["text"]
        assert "试跑账户" not in rows["600519"]["title"] and "试跑账户" not in rows["600519"]["text"]

    def test_exit_alert_labels_trial_account(self, tmp_db):
        """L4D-2：试跑账户穿越止损的平仓警报同样带账户标注。"""
        engine.ensure_account("v2")  # 试跑链路同款：先懒创建试跑账户（routes.iterate_trial 前置）
        tid = _open_trade(entry=10.0, qty=1000, stop_pct=0.08, account="v2")
        engine.check_stops({"600519": {"price": 9.0}})  # 穿越止损价 → 盘中平仓
        a = alerts.today_alerts()[0]
        assert a["kind"] == "stop_exit"
        assert "（试跑账户 v2）" in a["title"] and "（试跑账户 v2）" in a["text"]
        assert _trade(tid)["account"] == "v2" and _trade(tid)["status"] == "closed"

    def test_halted_or_missing_price_skipped(self, tmp_db):
        _open_trade()
        assert engine.check_stops({}) == []  # 无快照
        assert engine.check_stops({"600519": {"price": 0}}) == []  # 停牌/盘前 0 价

    def test_pending_entry_not_watched(self, tmp_db):
        with get_db() as db:
            db.execute(
                """INSERT INTO sim_trades (symbol, name, status, target_amount,
                                           strategy_version, created_at)
                   VALUES ('600519', '贵州茅台', 'pending_entry', 100000, 'v1',
                           datetime('now','localtime'))""")
        assert engine.check_stops({"600519": {"price": 5.0}}) == []  # 未成交不盯


# ---------------- 止损盯价调度（scheduler.stop_watch_job） ----------------

class TestStopWatchJob:
    def test_runs_inside_window(self, tmp_db, monkeypatch):
        called = []
        monkeypatch.setattr(engine, "check_stops", lambda: called.append(1))

        class FakeDT(datetime):
            @classmethod
            def now(cls):
                return cls(2026, 9, 14, 10, 30)

        monkeypatch.setattr(scheduler, "datetime", FakeDT)
        scheduler.stop_watch_job()
        assert called == [1]

    def test_skips_outside_window_and_non_trade_day(self, tmp_db, monkeypatch):
        called = []
        monkeypatch.setattr(engine, "check_stops", lambda: called.append(1))

        class FakeDT(datetime):
            @classmethod
            def now(cls):
                return cls(2026, 9, 14, 15, 5)  # 收盘后

        monkeypatch.setattr(scheduler, "datetime", FakeDT)
        scheduler.stop_watch_job()
        monkeypatch.setattr(trading_days, "is_trade_date", lambda d: False)

        class FakeDT2(datetime):
            @classmethod
            def now(cls):
                return cls(2026, 9, 14, 10, 30)  # 非交易日

        monkeypatch.setattr(scheduler, "datetime", FakeDT2)
        scheduler.stop_watch_job()
        assert called == []


# ---------------- 提醒中心（alerts：去重/净值快照/异常信号） ----------------

class TestRecordAlert:
    def test_dedup_key_unique(self, tmp_db):
        assert alerts.record_alert("stop_near", "t1", "x", symbol="600519",
                                   dedup_key="k:1") is True
        assert alerts.record_alert("stop_near", "t2", "y", symbol="600519",
                                   dedup_key="k:1") is False  # 同事件不重复发
        assert len(alerts.today_alerts()) == 1

    def test_today_alerts_empty_on_error(self, tmp_db, monkeypatch):
        monkeypatch.setattr(alerts, "get_db", lambda: (_ for _ in ()).throw(RuntimeError("x")))
        assert alerts.today_alerts() == []  # 表异常降级为空，不炸轮询接口


class TestEquitySnapshot:
    def test_snapshot_written_and_overwritten_same_day(self, tmp_db):
        from stock_monitor.db import get_setting

        assert alerts.record_equity_snapshot(1000000.0) is True
        alerts.record_equity_snapshot(1010000.0)  # 同日覆盖（补跑/重跑幂等）
        with get_db() as db:
            rows = [dict(r) for r in db.execute("SELECT * FROM equity_curve").fetchall()]
        assert len(rows) == 1 and rows[0]["equity"] == 1010000.0
        assert get_setting("daily_cycle_at") is None  # 未碰其他键

    def test_snapshot_from_account_summary(self, tmp_db):
        alerts.record_equity_snapshot()  # 缺省取 account_summary().equity
        with get_db() as db:
            row = db.execute("SELECT equity FROM equity_curve").fetchone()
        assert row["equity"] == 1000000.0  # 初始现金（无持仓）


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
            return (t - timedelta(days=n)).strftime("%Y-%m-%d")

        # 前一周（13~7 天前）：5 条 buy 全中（100%）；本周（6 天内）：3 条全亏（0%）→ 跌 100pp
        for i in range(5):
            _insert_buy_with_t5(f"6000{i}", "v1", d_ago(13 - i if i < 6 else 8), 5.0)
        for i in range(3):
            _insert_buy_with_t5(f"6001{i}", "v1", d_ago(i), -4.0)
        fired = alerts.check_hit_rate_drop()
        assert len(fired) == 1 and "v1" in fired[0] and "命中率" in fired[0]

    def test_silent_when_samples_insufficient(self, tmp_db, clean_alerts):
        t = datetime.strptime(today(), "%Y-%m-%d")

        def d_ago(n):
            return (t - timedelta(days=n)).strftime("%Y-%m-%d")

        # 前一周仅 2 条样本（<3）：静默
        for i in range(2):
            _insert_buy_with_t5(f"6000{i}", "v1", d_ago(10), 5.0)
        for i in range(3):
            _insert_buy_with_t5(f"6001{i}", "v1", d_ago(i), -4.0)
        assert alerts.check_hit_rate_drop() == []

    def test_mock_version_excluded(self, tmp_db, clean_alerts):
        t = datetime.strptime(today(), "%Y-%m-%d")

        def d_ago(n):
            return (t - timedelta(days=n)).strftime("%Y-%m-%d")

        for i in range(3):
            _insert_buy_with_t5(f"6000{i}", "mock", d_ago(10), 5.0)
        for i in range(3):
            _insert_buy_with_t5(f"6001{i}", "mock", d_ago(i), -4.0)
        assert alerts.check_hit_rate_drop() == []  # mock 不参与（口径同 DECISION-1）


class TestUnderperform:
    def _seed(self, dates, equities):
        with get_db() as db:
            for d, e in zip(dates, equities):
                db.execute(
                    "INSERT INTO equity_curve (date, equity, created_at) VALUES (?, ?, ?)",
                    (d, e, f"{d} 15:30:00"))

    def _mock_index(self, monkeypatch, dates, closes):
        from stock_monitor.datasource import kline

        df = pd.DataFrame({"date": dates, "close": closes})
        monkeypatch.setattr(kline, "fetch_kline",
                            lambda symbol, bars=140, fq="": df)

    def test_fires_after_5_consecutive_underperform_days(self, tmp_db, monkeypatch, clean_alerts):
        dates = ["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14"]
        # 净值每日 -1%（起点 100 共 6 个快照）；指数每日 +0.5% → 连续 5 日跑输
        eq = [100.0, 99.0, 98.01, 97.03, 96.06, 95.10]
        self._seed(dates, eq)
        self._mock_index(monkeypatch, dates, [1000, 1005, 1010, 1015, 1020, 1025])
        fired = alerts.check_underperform()
        assert len(fired) == 1 and "连续 5 个交易日" in fired[0] and "沪深300" in fired[0]

    def test_silent_when_index_outperforms_one_day(self, tmp_db, monkeypatch, clean_alerts):
        dates = ["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14"]
        eq = [100.0, 99.0, 98.01, 97.03, 96.06, 95.10]
        self._seed(dates, eq)
        # 指数第 3 天暴跌 -2%：净值当天跑赢 → 不成立
        self._mock_index(monkeypatch, dates, [1000, 1005, 1010, 989.8, 994.7, 999.7])
        assert alerts.check_underperform() == []

    def test_silent_when_snapshots_insufficient(self, tmp_db, monkeypatch, clean_alerts):
        dates = ["2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14"]  # 仅 5 个
        self._seed(dates, [100.0, 99.0, 98.0, 97.0, 96.0])
        self._mock_index(monkeypatch, dates, [1000, 1005, 1010, 1015, 1020])
        assert alerts.check_underperform() == []  # 上线初期快照不足：静默

    def test_silent_when_dates_misaligned(self, tmp_db, monkeypatch, clean_alerts):
        """快照日期与指数日K对不齐（缺跑/日历异常）：静默防误报。"""
        dates = ["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14"]
        self._seed(dates, [100.0, 99.0, 98.01, 97.03, 96.06, 95.10])
        # 指数缺 09-10 这天 → 对不齐
        partial_dates = ["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-11", "2026-09-14"]
        self._mock_index(monkeypatch, partial_dates, [1000, 1005, 1010, 1015, 1020])
        assert alerts.check_underperform() == []


class TestRunAnomalyChecks:
    def test_fires_and_cooldowns(self, tmp_db, monkeypatch, clean_alerts):
        """触发即入提醒区；冷却期内同信号不重发（防刷屏）。"""
        dates = ["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14"]
        with get_db() as db:
            for d, e in zip(dates, [100.0, 99.0, 98.01, 97.03, 96.06, 95.10]):
                db.execute("INSERT INTO equity_curve (date, equity, created_at) VALUES (?, ?, ?)",
                           (d, e, f"{d} 15:30:00"))
        from stock_monitor.datasource import kline
        monkeypatch.setattr(kline, "fetch_kline", lambda symbol, bars=140, fq="": pd.DataFrame(
            {"date": dates, "close": [1000, 1005, 1010, 1015, 1020, 1025]}))
        fired = alerts.run_anomaly_checks()
        assert len(fired) == 1 and "跑输" in fired[0]
        assert len(alerts.today_alerts()) == 1
        # 同日重跑（日循环/手动评估重复触发）：冷却 + dedup 双保险，不重发
        assert alerts.run_anomaly_checks() == []
        assert len(alerts.today_alerts()) == 1

    def test_cooldown_window_expires(self, tmp_db, clean_alerts):
        from stock_monitor.db import dumps, set_setting

        t = datetime.strptime(today(), "%Y-%m-%d")
        old = (t - timedelta(days=8)).strftime("%Y-%m-%d")
        set_setting("anomaly_alert_at", dumps({"underperf": old}))
        # 冷却已过（8 天 ≥ 7 天）：即便无新数据也不会误发（无触发则本就无信号）
        assert alerts._cooldown_ok("underperf", today()) is True
        recent = (t - timedelta(days=3)).strftime("%Y-%m-%d")
        set_setting("anomaly_alert_at", dumps({"underperf": recent}))
        assert alerts._cooldown_ok("underperf", today()) is False  # 3 天 < 7 天：压制
        assert alerts._cooldown_ok("hit_drop", today()) is True    # 不同信号独立冷却


# ---------------- 提醒区通道（routes + 模板渲染） ----------------

class TestAlertChannel:
    def test_intraday_events_includes_alerts(self, tmp_db):
        alerts.record_alert("stop_near", "持仓警报·临近止损 600519", "现价 9.3 …",
                            symbol="600519", dedup_key="k:route")
        resp = routes.intraday_events()
        data = json.loads(resp.body)
        assert data["alerts"][0]["kind"] == "stop_near"
        assert "events" in data and "time" in data

    def test_dashboard_renders_alert_area_three_styles(self, tmp_db):
        alerts.record_alert("stop_exit", "持仓警报·已止损平仓 600519", "已按 9.10 平仓",
                            symbol="600519", dedup_key="k:exit")
        alerts.record_alert("stop_near", "持仓警报·临近止损 000858", "距止损不足 1.5%",
                            symbol="000858", dedup_key="k:near")
        alerts.record_alert("anomaly", "异常信号", "策略 v1 buy 命中率较前一周下滑 12 个百分点",
                            dedup_key="k:anom")
        html = client.get("/").text
        assert "提醒区" in html
        assert "持仓警报·已止损平仓 600519" in html and "已按 9.10 平仓" in html
        assert "持仓警报·临近止损 000858" in html
        assert "命中率" in html

    def test_dashboard_no_alert_card_when_empty(self, tmp_db):
        html = client.get("/").text
        assert 'id="tbar"' not in html  # 无事件无提醒不渲染提醒卡（JS 常量除外）

    def test_template_guardrails(self):
        """T4 机制护栏：提醒区轮询仍走 DOM 插入与 whenIdle，不整页刷新。"""
        from pathlib import Path

        tpl = (Path(__file__).parents[1] / "src/stock_monitor/web/templates/dashboard.html").read_text()
        assert "renderTBar(evts, alerts)" in tpl
        assert "whenIdle(() => renderTBar(evts, alerts))" in tpl
        assert "location.reload" not in tpl
        assert "/intraday/events" in tpl
        # 补跑行护栏（DECISION-14 可见性）
        assert "补跑" in tpl
