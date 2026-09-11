"""模拟盘引擎测试：mock 行情与交易日历，全流程不触网。"""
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
