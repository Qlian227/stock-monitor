"""模拟盘引擎测试：mock 行情与交易日历，全流程不触网。"""
from pathlib import Path

import pandas as pd
import pytest

from stock_monitor import trading_days
from stock_monitor.datasource import stock
from stock_monitor.paper import engine


def analysis(decision: str, symbol: str = "600519") -> dict:
    return {"id": 1, "symbol": symbol, "name": "贵州茅台", "decision": decision, "strategy_version": "v1"}


def bars_df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def set_bars(monkeypatch, bars: dict):
    """按 symbol 注入合成日K（engine._latest_bar 取最后一根）。"""
    def fake_fetch_daily(symbol, bars_count=30):
        return bars_df(bars[symbol])
    monkeypatch.setattr(stock, "fetch_daily", lambda s, bars=30: fake_fetch_daily(s, bars_count=30))


@pytest.fixture
def fixed_cal(monkeypatch):
    """交易日历：trade_days_between 返回 start/end 中编码的差值（便于控制持仓天数）。"""
    monkeypatch.setattr(trading_days, "trade_days_between", lambda start, end: 5)
    return monkeypatch


class TestHandleDecision:
    def test_buy_creates_pending(self, tmp_db):
        trade_id = engine.handle_decision(analysis("buy"))
        assert trade_id is not None
        pos = engine.positions()
        assert len(pos) == 1
        assert pos[0]["status"] == "pending_entry"
        assert pos[0]["target_amount"] == 100_000
        assert engine.get_account()["cash"] == 1_000_000  # 未成交不扣钱

    def test_duplicate_buy_rejected(self, tmp_db):
        engine.handle_decision(analysis("buy"))
        assert engine.handle_decision(analysis("buy")) is None
        assert len(engine.positions()) == 1

    def test_insufficient_cash_rejected(self, tmp_db):
        from stock_monitor.db import get_db
        with get_db() as db:
            db.execute("UPDATE sim_account SET cash = 50000 WHERE id = 1")
        assert engine.handle_decision(analysis("buy")) is None

    def test_hold_creates_nothing(self, tmp_db):
        assert engine.handle_decision(analysis("hold")) is None
        assert engine.positions() == []

    def test_avoid_closes_open_position(self, tmp_db, monkeypatch):
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100, "close": 95,
                                          "high": 100, "low": 95, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")  # 成交
        engine.handle_decision(analysis("avoid"), decision_time="2999-01-01 15:15:00")
        trades = engine.trades()
        assert trades[0]["status"] == "closed"
        assert trades[0]["exit_reason"] == "llm_avoid"
        assert trades[0]["exit_price"] == 95
        # 现金 = 100万 - 10万股*100元 + 1000股*95元
        assert engine.get_account()["cash"] == pytest.approx(995_000)


class TestSettle:
    def test_fills_pending_next_day(self, tmp_db, monkeypatch):
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 101.0,
                                          "high": 102, "low": 99, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        summary = engine.settle(date="2999-01-01")
        assert summary["filled"] == 1
        pos = engine.positions()[0]
        assert pos["status"] == "open"
        assert pos["entry_price"] == 100.0
        assert pos["quantity"] == 1000  # 10万/100元 = 10手整
        assert engine.get_account()["cash"] == pytest.approx(900_000)

    def test_high_price_stock_buys_one_lot(self, tmp_db, monkeypatch):
        """高价股（固定仓位不足一手）：现金够就买一手。"""
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 1250.0, "close": 1260.0,
                                          "high": 1260, "low": 1240, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")
        pos = engine.positions()[0]
        assert pos["status"] == "open"
        assert pos["quantity"] == 100
        assert engine.get_account()["cash"] == pytest.approx(1_000_000 - 125_000)

    def test_same_day_not_filled(self, tmp_db, monkeypatch):
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 101.0,
                                          "high": 102, "low": 99, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        summary = engine.settle(date=str(__import__("datetime").date.today()))
        assert summary["skipped"] >= 1
        assert engine.positions()[0]["status"] == "pending_entry"

    @pytest.mark.parametrize(
        "close, expected_reason",
        [(91.9, "stop_loss"), (120.5, "take_profit"), (100.0, "max_hold")],
    )
    def test_exit_rules(self, tmp_db, monkeypatch, fixed_cal, close, expected_reason):
        # fixed_cal: trade_days_between → 5（不到 max_hold），max_hold 场景单独覆盖
        if expected_reason == "max_hold":
            monkeypatch.setattr(trading_days, "trade_days_between", lambda start, end: 20)
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": close,
                                          "high": close, "low": close, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")   # 成交 entry=100
        engine.settle(date="2999-01-02")   # 结算检查平仓
        trades = engine.trades()
        assert trades[0]["status"] == "closed"
        assert trades[0]["exit_reason"] == expected_reason
        expected_pnl = (close - 100.0) * 1000
        assert trades[0]["pnl"] == pytest.approx(expected_pnl)

    def test_no_exit_within_limits(self, tmp_db, monkeypatch, fixed_cal):
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 105.0,
                                          "high": 105, "low": 105, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")
        engine.settle(date="2999-01-02")
        assert engine.positions()[0]["status"] == "open"
        assert engine.positions()[0]["last_price"] == 105.0


class TestAtrAdaptiveStop:
    def test_stop_pct_applied_at_fill(self, tmp_db, monkeypatch, fixed_cal):
        """成交时锁定 ATR 止损线 5%：跌 6% 触发（全局 -8% 不会触发）。"""
        monkeypatch.setattr(engine, "_atr_stop_pct", lambda s, as_of=None: 0.05)
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 101.0,
                                          "high": 102, "low": 99, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")  # 成交，stop_pct=0.05
        assert engine.positions()[0]["stop_pct"] == 0.05
        set_bars(monkeypatch, {"600519": {"date": "2999-01-02", "open": 96.0, "close": 94.0,
                                          "high": 97, "low": 93, "volume": 1}})
        engine.settle(date="2999-01-02")  # -6% ≤ -5% → 自适应止损
        trades = engine.trades()
        assert trades[0]["status"] == "closed"
        assert trades[0]["exit_reason"] == "stop_loss"

    def test_stop_pct_widened_avoids_panic_exit(self, tmp_db, monkeypatch, fixed_cal):
        """高波动股止损放宽到 15%：跌 10% 不触发止损（旧全局 -8% 会误杀）。"""
        monkeypatch.setattr(engine, "_atr_stop_pct", lambda s, as_of=None: 0.15)
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 101.0,
                                          "high": 102, "low": 99, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")
        set_bars(monkeypatch, {"600519": {"date": "2999-01-02", "open": 92.0, "close": 90.0,
                                          "high": 93, "low": 89, "volume": 1}})
        engine.settle(date="2999-01-02")  # -10% > -15% → 不止损
        assert engine.positions()[0]["status"] == "open"

    def test_old_rows_fall_back_to_global_stop(self, tmp_db, monkeypatch, fixed_cal):
        """旧行 stop_pct 为 NULL：回退全局 -8% 止损（向后兼容）。"""
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 101.0,
                                          "high": 102, "low": 99, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")
        from stock_monitor.db import get_db
        with get_db() as db:
            db.execute("UPDATE sim_trades SET stop_pct = NULL")  # 模拟旧行为
        set_bars(monkeypatch, {"600519": {"date": "2999-01-02", "open": 93.0, "close": 91.9,
                                          "high": 94, "low": 91, "volume": 1}})
        engine.settle(date="2999-01-02")  # -8.1% ≤ -8% → 全局止损
        assert engine.trades()[0]["exit_reason"] == "stop_loss"


class TestAccountSummary:
    def test_summary_after_fill(self, tmp_db, monkeypatch):
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 103.0,
                                          "high": 103, "low": 100, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")
        s = engine.account_summary()
        assert s["cash"] == pytest.approx(900_000)
        assert s["market_value"] == pytest.approx(103_000)  # 1000股 * 最新价103
        assert s["equity"] == pytest.approx(1_003_000)
        assert s["total_pnl"] == pytest.approx(3_000)


class TestPortfolioConstraints:
    def test_suggested_position_scales_target(self, tmp_db):
        a = analysis("buy")
        a["suggested_position"] = 0.3
        engine.handle_decision(a)
        assert engine.positions()[0]["target_amount"] == pytest.approx(30_000)

    def test_sector_cap_rejects_fifth(self, tmp_db):
        """同行业上限 40%：10万/笔 → 前4笔通过，第5笔被拒。"""
        for i in range(4):
            a = analysis("buy", symbol=f"6000{i:02d}")
            a["industry"] = "白酒"
            assert engine.handle_decision(a) is not None
        a = analysis("buy", symbol="600099")
        a["industry"] = "白酒"
        assert engine.handle_decision(a) is None
        assert len(engine.positions()) == 4

    def test_total_cap_rejects_ninth(self, tmp_db):
        """总仓位上限 80%：10万/笔 × 不同行业 → 前8笔通过，第9笔被拒。"""
        for i in range(8):
            a = analysis("buy", symbol=f"0000{i:02d}")
            a["industry"] = f"行业{i}"
            assert engine.handle_decision(a) is not None
        a = analysis("buy", symbol="000099")
        a["industry"] = "行业9"
        assert engine.handle_decision(a) is None

    def test_industry_stored_on_trade(self, tmp_db):
        a = analysis("buy")
        a["industry"] = "白酒"
        engine.handle_decision(a)
        assert engine.positions()[0]["industry"] == "白酒"

    def test_industry_from_snapshot_fallback(self, tmp_db):
        a = analysis("buy")
        a["snapshot"] = {"stock": {"industry": "半导体"}}
        engine.handle_decision(a)
        assert engine.positions()[0]["industry"] == "半导体"


def insert_trade(strategy_version: str, status: str, pnl: float | None = None,
                 quantity: int = 0, last_price: float | None = None) -> None:
    """直接造 sim_trades 行（不经 handle_decision，便于模拟 mock 历史数据）。"""
    from stock_monitor.db import get_db

    with get_db() as db:
        db.execute(
            """INSERT INTO sim_trades (symbol, name, quantity, status, entry_price, exit_price,
                   exit_date, exit_reason, pnl, last_price, target_amount, strategy_version, created_at)
               VALUES ('000001', '平安银行', ?, ?, 10.0, ?, '2026-08-12', 'max_hold', ?, ?,
                       100000, ?, '2026-08-01')""",
            (quantity, status, 21.8 if pnl is not None else None, pnl, last_price, strategy_version),
        )


class TestMockIsolation:
    """DECISION-1：mock 测试交易默认剔除 KPI 与列表；include_mock=True 测试视图可查。"""

    def test_summary_excludes_mock_closed_pnl(self, tmp_db):
        insert_trade("mock", "closed", pnl=11823.0)
        s = engine.account_summary()
        assert s["cash"] == 1_000_000          # 账户重置口径：现金 = 初始资金
        assert s["total_pnl"] == 0             # mock 盈亏不进 KPI
        assert s["mock_trades"] == 1 and s["mock_pnl"] == 11823.0

    def test_summary_excludes_mock_open_market_value(self, tmp_db):
        insert_trade("mock", "open", quantity=1000, last_price=12.0)
        s = engine.account_summary()
        assert s["market_value"] == 0 and s["equity"] == 1_000_000
        s2 = engine.account_summary(include_mock=True)
        assert s2["market_value"] == pytest.approx(12_000)  # 总权益=现金+市值（含 mock）仍自洽
        assert s2["equity"] == pytest.approx(1_012_000)

    def test_lists_exclude_mock_but_keep_real(self, tmp_db):
        insert_trade("mock", "closed", pnl=100.0)
        insert_trade("v1", "closed", pnl=-50.0)
        assert [t["strategy_version"] for t in engine.trades()] == ["v1"]
        assert len(engine.trades(include_mock=True)) == 2

    def test_positions_filter(self, tmp_db):
        insert_trade("mock", "open", quantity=100, last_price=11.0)
        insert_trade("v1", "pending_entry")
        assert [p["strategy_version"] for p in engine.positions()] == ["v1"]
        assert len(engine.positions(include_mock=True)) == 2

    def test_summary_kpi_consistency_with_real_trade(self, tmp_db, monkeypatch):
        """真实交易下 KPI 自洽：总权益=现金+市值，总盈亏=权益-初始资金。"""
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 103.0,
                                          "high": 103, "low": 100, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")
        s = engine.account_summary()
        assert s["cash"] == pytest.approx(900_000)
        assert s["market_value"] == pytest.approx(103_000)
        assert s["equity"] == pytest.approx(s["cash"] + s["market_value"])
        assert s["total_pnl"] == pytest.approx(3_000)  # 浮动盈亏计入，mock 不掺入
        # 对账等式：现金 = 初始资金 + 已实现盈亏 - 持仓占用（L2-3 修正后）
        assert s["realized_pnl"] == 0
        assert s["open_cost"] == pytest.approx(100_000)
        assert s["cash"] == pytest.approx(s["initial_capital"] + s["realized_pnl"] - s["open_cost"])

    def test_reconcile_after_real_close(self, tmp_db, monkeypatch, fixed_cal):
        """真实平仓后：已实现盈亏进对账，持仓占用归零，等式仍自洽。"""
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100.0, "close": 100.0,
                                          "high": 100, "low": 100, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.settle(date="2999-01-01")
        set_bars(monkeypatch, {"600519": {"date": "2999-01-02", "open": 121.0, "close": 121.0,
                                          "high": 121, "low": 121, "volume": 1}})
        engine.settle(date="2999-01-02")  # 止盈平仓 +21 元/股（+21% ≥ 20%）
        s = engine.account_summary()
        assert s["realized_pnl"] == pytest.approx(21_000)
        assert s["open_cost"] == 0
        assert s["cash"] == pytest.approx(s["initial_capital"] + s["realized_pnl"] - s["open_cost"])
        assert s["total_pnl"] == pytest.approx(21_000)  # 与对账一致，不再打架


class TestResetScript:
    """一次性脚本 scripts/reset_paper_account.py：重置现金回初始资金、幂等。"""

    def _load(self):
        import importlib.util

        path = Path(__file__).parents[1] / "scripts" / "reset_paper_account.py"
        spec = importlib.util.spec_from_file_location("reset_paper_account", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_reset_moves_cash_back_to_capital(self, tmp_db):
        from stock_monitor.db import get_db

        with get_db() as db:
            db.execute("UPDATE sim_account SET cash = 1011823.0 WHERE id = 1")
        r = self._load().reset_account()
        assert r["ok"] and not r["noop"]
        assert r["cash_before"] == pytest.approx(1_011_823.0)
        assert r["cash_after"] == pytest.approx(1_000_000.0)
        with get_db() as db:
            row = db.execute("SELECT cash FROM sim_account WHERE id = 1").fetchone()
        assert row["cash"] == pytest.approx(1_000_000.0)

    def test_reset_is_noop_when_already_initial(self, tmp_db):
        r = self._load().reset_account()
        assert r["ok"] and r["noop"]
        assert r["cash_after"] == pytest.approx(1_000_000.0)

    def test_reset_refuses_when_real_trades_exist(self, tmp_db):
        """护栏：存在真实策略（非 mock）平仓交易时拒绝重置（L2-6）。"""
        from stock_monitor.db import get_db

        insert_trade("v1", "closed", pnl=500.0)
        r = self._load().reset_account()
        assert not r["ok"]
        assert "真实策略平仓交易" in r["reason"]
        with get_db() as db:  # 现金未被改动
            row = db.execute("SELECT cash FROM sim_account WHERE id = 1").fetchone()
        assert row["cash"] == pytest.approx(1_000_000.0)
