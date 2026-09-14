"""复盘模块测试：mock 行情，验证 T+N 跟踪与统计逻辑。"""
import pytest

from stock_monitor import trading_days  # noqa: F401  确保模块可导入
from stock_monitor.datasource import kline, stock
from stock_monitor.db import get_db
from stock_monitor.review import evaluator, stats


def insert_analysis(symbol="600519", decision="buy", created_at="2026-01-05 15:15:00",
                    price=100.0, version="v1") -> int:
    with get_db() as db:
        cur = db.execute(
            """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                     price_at_decision, strategy_version, snapshot, created_at)
               VALUES (?, ?, ?, 0.7, '[]', '[]', '', ?, ?, '{}', ?)""",
            (symbol, symbol, decision, price, version, created_at),
        )
        return cur.lastrowid


def hist_from(closes, start="2026-01-05"):
    import pandas as pd
    dates = pd.bdate_range(start, periods=len(closes)).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "close": closes,
                         "open": closes, "high": closes, "low": closes, "volume": [1] * len(closes)})


@pytest.fixture
def fake_hist(monkeypatch):
    """个股：决策日 2026-01-05 收盘 100，之后 30 个交易日每日 +1%。
       沪深300：决策后 5 日 +2%。"""
    stock_closes = [100 * (1.01**i) for i in range(31)]
    idx_closes = [3000 * (1 + 0.02 * min(i, 5) / 5) for i in range(31)]
    monkeypatch.setattr(stock, "fetch_daily", lambda s, days=140, bars=140: hist_from(stock_closes))
    monkeypatch.setattr(kline, "fetch_kline", lambda sym, bars=140, fq="": hist_from(idx_closes))
    return stock_closes


class TestEvaluate:
    def test_t_values_computed(self, tmp_db, monkeypatch, fake_hist):
        aid = insert_analysis(price=100.0, created_at="2026-01-05 15:15:00")
        with get_db() as db:
            row = dict(db.execute("SELECT * FROM analyses WHERE id = ?", (aid,)).fetchone())
        outcome = evaluator.evaluate_analysis(row)
        # 决策后第1/5/20日收盘 = 100*1.01^n，涨幅 = (1.01^n - 1)*100
        assert outcome["t1_pct"] == pytest.approx(1.0, abs=0.1)
        assert outcome["t5_pct"] == pytest.approx((1.01**5 - 1) * 100, abs=0.2)
        assert outcome["t20_pct"] == pytest.approx((1.01**20 - 1) * 100, abs=0.2)
        assert outcome["idx_t5_pct"] == pytest.approx(2.0, abs=0.1)
        assert outcome["excess_t5_pct"] == pytest.approx(outcome["t5_pct"] - 2.0, abs=0.2)

    def test_evaluate_pending_persists(self, tmp_db, monkeypatch, fake_hist):
        insert_analysis()
        n = evaluator.evaluate_pending()
        assert n == 1
        with get_db() as db:
            row = db.execute("SELECT * FROM decision_outcomes").fetchone()
            assert row["t5_pct"] is not None
        # t20 已补满后再跑，不再是待评估对象（upsert 幂等）
        assert evaluator.evaluate_pending() == 0

    def test_today_decision_skipped(self, tmp_db, monkeypatch, fake_hist):
        from stock_monitor.db import now
        insert_analysis(created_at=now())
        assert evaluator.evaluate_pending() == 0


class TestStats:
    def _seed(self, version, decisions):
        for d in decisions:
            aid = insert_analysis(decision=d["decision"], version=version)
            with get_db() as db:
                db.execute(
                    """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close,
                            t1_pct, t5_pct, t20_pct, idx_t5_pct, excess_t5_pct, updated_at)
                       VALUES (?, '600519', ?, 100, 1, ?, 5, 2, ?, '2026-01-06')""",
                    (aid, d["decision"], d["t5"], d["t5"] - 2),
                )

    def test_grouped_by_version(self, tmp_db):
        self._seed("v1", [{"decision": "buy", "t5": 3.0}, {"decision": "buy", "t5": -1.0},
                          {"decision": "hold", "t5": 0.5}])
        self._seed("v2", [{"decision": "buy", "t5": 6.0}, {"decision": "buy", "t5": 4.0}])
        result = {s["strategy_version"]: s for s in stats.strategy_stats()}
        v1, v2 = result["v1"], result["v2"]
        assert v1["n_buy"] == 2 and v1["buy_with_t5"] == 2 and v1["buy_hit_t5"] == 1
        assert v1["hit_rate_t5"] == 50.0
        assert v1["avg_buy_t5"] == pytest.approx(1.0)
        assert v1["avg_excess_t5"] == pytest.approx(-1.0)
        assert v2["hit_rate_t5"] == 100.0 and v2["avg_buy_t5"] == 5.0

    def test_trade_stats(self, tmp_db):
        self._seed("v1", [{"decision": "buy", "t5": 1.0}])
        with get_db() as db:
            for pnl in (500, -200, 100):
                db.execute(
                    """INSERT INTO sim_trades (analysis_id, symbol, name, quantity, status,
                           entry_price, exit_price, exit_reason, pnl, target_amount, strategy_version, created_at)
                       VALUES (1, '600519', 'X', 1000, 'closed', 100, 100, 'take_profit', ?, 100000, 'v1', '2026-01-05')""",
                    (pnl,),
                )
        s = stats.strategy_stats()[0]
        assert s["n_closed"] == 3
        assert s["n_win"] == 2
        assert s["trade_win_rate"] == 66.7
        assert s["total_pnl"] == 400


class TestStatsMockFilter:
    """DECISION-1：复盘统计默认剔除 mock 测试版本，include_mock=True 测试视图保留。"""

    def test_mock_excluded_by_default(self, tmp_db):
        insert_analysis(version="mock", symbol="000001")
        insert_analysis(version="v1")
        versions = [s["strategy_version"] for s in stats.strategy_stats()]
        assert versions == ["v1"]  # 默认视图无 mock 行

    def test_mock_kept_with_switch(self, tmp_db):
        insert_analysis(version="mock", symbol="000001")
        insert_analysis(version="v1")
        versions = {s["strategy_version"] for s in stats.strategy_stats(include_mock=True)}
        assert versions == {"mock", "v1"}
