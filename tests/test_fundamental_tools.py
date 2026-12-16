"""基本面与估值锚工具测试（提示词 F）：mock akshare / em，不触网。"""
import pandas as pd
import pytest

from stock_monitor import cache, llmtools
from stock_monitor.analyzer import format_context
from stock_monitor.llmtools import _pe_percentile, _ttm_ladder_from_cumulative

from tests.test_analyzer import fake_snapshot

# 2024Q1~2026Q2 累计归母净利（元）：单期 100/110/120/130/110/120/130/140/120/130
FAKE_PERIODS = ["20240331", "20240630", "20240930", "20241231",
                "20250331", "20250630", "20250930", "20251231",
                "20260331", "20260630"]
FAKE_CUMUL = [100.0, 210.0, 330.0, 460.0, 110.0, 230.0, 360.0, 500.0, 120.0, 250.0]


def fake_abstract_df() -> pd.DataFrame:
    """列序对齐真实接口：报告期**降序**（最新在前）。"""
    data = {"选项": [], "指标": []}
    for p in reversed(FAKE_PERIODS):
        data[p] = []
    desc = list(reversed(FAKE_PERIODS))
    desc_cumul = list(reversed(FAKE_CUMUL))
    def add_row(name, vals):
        data["选项"].append("常用指标")
        data["指标"].append(name)
        for p, v in zip(desc, vals):
            data[p].append(v)
    add_row("归母净利润", desc_cumul)
    add_row("营业总收入", [v * 3 for v in desc_cumul])
    add_row("经营现金流量净额", [v * 0.9 for v in desc_cumul])
    add_row("营业总收入增长率", [5.0] * len(desc))
    add_row("归属母公司净利润增长率", [-1.95] * len(desc))
    add_row("净资产收益率(ROE)", [16.75] * len(desc))
    add_row("毛利率", [91.0] * len(desc))
    return pd.DataFrame(data)


class TestTtmLadder:
    def test_rolling_ttm(self):
        ladder = dict(_ttm_ladder_from_cumulative(FAKE_PERIODS, FAKE_CUMUL))
        assert ladder["20241231"] == pytest.approx(460.0)   # 100+110+120+130
        assert ladder["20251231"] == pytest.approx(500.0)   # 110+120+130+140
        assert ladder["20260630"] == pytest.approx(520.0)   # 130+140+120+130
        assert "20240630" not in ladder  # 不足四季不出阶梯

    def test_gap_breaks_ladder(self):
        # 抽掉 20250630（中间缺口）→ 跨缺口的窗口全部失效
        periods = [p for p in FAKE_PERIODS if p != "20250630"]
        cumul = [c for p, c in zip(FAKE_PERIODS, FAKE_CUMUL) if p != "20250630"]
        ladder = dict(_ttm_ladder_from_cumulative(periods, cumul))
        assert ladder["20241231"] == pytest.approx(460.0)  # 缺口前不受影响
        assert "20251231" not in ladder and "20260630" not in ladder


class TestPePercentile:
    def _dates(self, n):
        return pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d").tolist()

    def test_constant_profit_pe_tracks_price(self):
        # 单阶梯每股TTM=10：PE=close/10，价格创新高 → 分位 100
        closes = [10.0 + i * 0.1 for i in range(100)]
        pe, pct = _pe_percentile(closes, self._dates(100), [("2024-01-01", 10.0)])
        assert pe == pytest.approx(closes[-1] / 10)
        assert pct == 100.0

    def test_rolling_ttm_changes_percentile(self):
        # 与提示词原算法的差异验证：净利上台阶后，同样的价格分位下降（估值变便宜）
        closes = [20.0] * 100
        # 前 60 日 TTM/股=10（PE=2），第 61 日起 TTM/股=20（PE=1）→ 当前 PE 处最低分位
        dates = self._dates(100)
        ps = [("2024-01-01", 10.0), (dates[60], 20.0)]
        pe, pct = _pe_percentile(closes, dates, ps)
        assert pe == pytest.approx(1.0)
        assert pct < 50.0

    def test_insufficient_data_none(self):
        assert _pe_percentile([1.0] * 10, self._dates(10), [("2024-01-01", 1.0)]) is None


class TestFundamentalTool:
    def test_snapshot_renders(self, monkeypatch):
        import akshare as ak
        cache._cache.clear()
        monkeypatch.setattr(ak, "stock_financial_abstract", lambda symbol: fake_abstract_df())
        out = llmtools.execute_tool("get_fundamental_snapshot", {}, {"stock": {"symbol": "600519"}})
        assert "600519" in out and "归母净利" in out and "ROE" in out
        assert "16.8%" in out  # ROE 16.75 → 16.8
        # 「最近 4 期」必须取最新的四期（列降序取前 4）
        assert "20260630 / 20260331 / 20251231 / 20250930" in out
        assert "20240930" not in out

    def test_forecast_hit_and_miss(self, monkeypatch):
        monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-07-22")
        cache._cache.clear()
        monkeypatch.setattr(llmtools, "_quarter_data", lambda *args: pd.DataFrame([
            {"股票代码": "600519", "预告类型": "预增", "报告期": "2026-06-30", "预测指标": "归母净利润",
             "业绩变动幅度": 30.5, "公告日期": "2026-07-20"},
        ]))
        out = llmtools.execute_tool("get_earnings_forecast", {}, {"stock": {"symbol": "600519"}})
        assert "预增" in out and "+30.5%" in out and "2026-07-20" in out
        out2 = llmtools.execute_tool("get_earnings_forecast", {}, {"stock": {"symbol": "000001"}})
        assert "无业绩预告" in out2

    def test_valuation(self, monkeypatch):
        import akshare as ak

        from stock_monitor.datasource import em, kline
        cache._cache.clear()
        monkeypatch.setattr(ak, "stock_financial_abstract", lambda symbol: fake_abstract_df())
        monkeypatch.setattr(em, "stock_spot", lambda s: {"code":s, "price": 20.0, "total_shares": 100.0})
        rows = [{"date": str(d), "close": 20.0 + (i % 5), "volume": 100.0} for i, d in enumerate(
            pd.date_range("2026-01-01", periods=100).strftime("%Y-%m-%d"))]
        monkeypatch.setattr(kline, "fetch_kline", lambda tc, bars=750, fq="": pd.DataFrame(rows))
        out = llmtools.execute_tool("get_valuation_percentile", {}, {"stock": {"symbol": "600519"}})
        assert "PE-TTM" in out and "分位" in out

    def test_valuation_degrades_for_young_stock(self, monkeypatch):
        import akshare as ak
        cache._cache.clear()
        df = fake_abstract_df()[["选项", "指标", "20260331", "20260630"]]
        monkeypatch.setattr(ak, "stock_financial_abstract", lambda symbol: df)
        out = llmtools.execute_tool("get_valuation_percentile", {}, {"stock": {"symbol": "600519"}})
        assert "上市未满一年" in out


class TestHaltedRender:
    def test_halted_annotated(self):
        snap = fake_snapshot()
        snap["stock"]["halted"] = True
        assert "今日停牌" in format_context(snap)

    def test_not_halted_no_mark(self):
        snap = fake_snapshot()
        snap["stock"]["halted"] = False
        assert "今日停牌" not in format_context(snap)


class TestTrendTemplate:
    def test_fundamental_anchor_section_present(self):
        from stock_monitor.analyzer import load_strategy

        assert "基本面锚规则" in load_strategy("trend")
