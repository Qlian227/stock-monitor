"""复盘报告生成器测试：合成决策与交易，验证净值重建与验收判定。"""
import pytest

from stock_monitor import report
from stock_monitor.db import get_db


def seed_outcome(db, symbol, decision, t5, excess=None, conf=0.6, version="v1",
                 created="2026-08-01", snapshot=None):
    cur = db.execute(
        """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                 price_at_decision, strategy_version, snapshot, created_at)
           VALUES (?, ?, ?, ?, '[]', '[]', '', 10.0, ?, ?, ?)""",
        (symbol, symbol, decision, conf, version, snapshot, created),
    )
    db.execute(
        """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close, t5_pct, excess_t5_pct)
           VALUES (?, ?, ?, 10.0, ?, ?)""",
        (cur.lastrowid, symbol, decision, t5, excess if excess is not None else t5),
    )


def seed_trade(db, symbol, qty=1000, entry=10.0, entry_date="2026-08-01", exit_date=None,
               exit_price=None, pnl=None, status="open"):
    db.execute(
        """INSERT INTO sim_trades (symbol, name, quantity, status, entry_price, entry_date,
                                   exit_price, exit_date, pnl, target_amount, strategy_version, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 100000, 'v1', ?)""",
        (symbol, symbol, qty, status, entry, entry_date, exit_price, exit_date, pnl, entry_date),
    )


class TestAcceptance:
    def test_all_pass_when_metrics_good(self):
        values = [70.0, 1.2, 3.0, 8.0]
        assert all(judge(v) for (_, _, judge), v in zip(report.ACCEPTANCE, values))

    def test_boundary_values(self):
        values = [55.0, 0.5, 0.0, 15.0]  # 恰好达标
        assert all(judge(v) for (_, _, judge), v in zip(report.ACCEPTANCE, values))

    def test_none_values_fail_closed(self):
        assert all(not judge(None) for _, _, judge in report.ACCEPTANCE)


class TestEquitySeries:
    def test_reconstruction(self, tmp_db, monkeypatch):
        import pandas as pd

        dates = [f"2026-08-0{d}" for d in (1, 2, 3, 4, 5)]
        csi = pd.DataFrame({"date": dates, "close": [3000, 3030, 3060, 3090, 3120]})
        closes = {"600519": dict(zip(dates, [10.0, 10.5, 11.0, 10.8, 11.2]))}
        monkeypatch.setattr(report, "_csi300_daily", lambda: csi)
        monkeypatch.setattr(report, "_closes", lambda s: closes.get(s, {}))

        with get_db() as db:
            # 一笔已平仓（+1000）+ 一笔持仓浮盈
            seed_trade(db, "600519", qty=1000, entry=10.0, entry_date="2026-08-01",
                       exit_date="2026-08-02", exit_price=11.0, pnl=1000.0, status="closed")
            seed_trade(db, "000001", qty=1000, entry=10.0, entry_date="2026-08-02", status="open")
            closes["000001"] = dict(zip(dates, [9.9, 10.0, 10.2, 10.5, 10.6]))

        eq = report.equity_series()
        assert eq["range"] == "2026-08-01 ~ 2026-08-05"
        # 8-01: 持仓600519@10 → 无浮盈；equity=100万
        assert eq["equity"][0] == pytest.approx(1_000_000)
        # 8-03: 600519 已平仓 +1000；000001 浮盈 (10.2-10)*1000=200
        assert eq["equity"][2] == pytest.approx(1_001_200)
        # 8-05: +1000 + (10.6-10)*1000=600
        assert eq["equity"][4] == pytest.approx(1_001_600)
        assert eq["max_dd"] == pytest.approx(0.0)
        assert eq["net_vs_csi300"] is not None


class TestAttribution:
    def test_slices_with_synthetic_buys(self, tmp_db, monkeypatch):
        import pandas as pd

        dates = [f"2026-08-0{d}" for d in (1, 2)]
        csi = pd.DataFrame({"date": ["2026-07-31"] + dates, "close": [3000, 3060, 3030]})
        monkeypatch.setattr(report, "_csi300_daily", lambda: csi)

        with get_db() as db:
            # 8-01 大盘涨日、板块涨、高置信 → 盈利；8-02 大盘跌日、板块跌、低置信 → 亏损
            seed_outcome(db, "600001", "buy", 3.0, excess=2.5, conf=0.8, created="2026-08-01",
                         snapshot='{"stock": {"board_today": {"pct_change": 1.5}}}')
            seed_outcome(db, "600002", "buy", -2.0, excess=-1.5, conf=0.5, created="2026-08-02",
                         snapshot='{"stock": {"board_today": {"pct_change": -1.0}}}')

        slices = report.attribution_slices()
        by_name = {s["name"]: s for s in slices}
        up_day = by_name["大盘环境"]
        assert up_day["a"]["n"] == 1 and up_day["a"]["hit_rate"] == 100.0
        assert up_day["b"]["n"] == 1 and up_day["b"]["hit_rate"] == 0.0
        conf = by_name["置信度校准"]
        assert conf["a"]["n"] == 1 and conf["b"]["n"] == 1
        board = by_name["板块顺逆势"]
        assert board["a"]["n"] == 1 and board["b"]["n"] == 1  # 逆势=板块跌日买
