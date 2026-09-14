"""供给冲击与宏观工具测试（提示词 G）：mock akshare，不触网。"""
from datetime import datetime, timedelta

import akshare as ak
import pandas as pd
import pytest

from stock_monitor import cache, llmtools, trading_days
from stock_monitor.datasource import stock

TODAY = "2026-09-11"


@pytest.fixture(autouse=True)
def _fix_time(monkeypatch):
    monkeypatch.setattr("stock_monitor.db.today", lambda: TODAY)


def snap(symbol="600519"):
    return {"stock": {"symbol": symbol}}


class TestSupplyShock:
    def test_all_three_sources(self, monkeypatch):
        cache._cache.clear()
        monkeypatch.setattr(ak, "stock_restricted_release_queue_em", lambda symbol: pd.DataFrame([
            {"解禁时间": "2026-10-15", "实际解禁数量": 2e8, "占总市值比例": 0.015},  # 接口为小数（1.5%）
            {"解禁时间": "2027-06-01", "实际解禁数量": 5e8, "占总市值比例": 0.03},  # 90 日外
        ]))
        recent = (datetime.strptime(TODAY, "%Y-%m-%d") - timedelta(days=5)).strftime("%Y-%m-%d")
        monkeypatch.setattr(ak, "stock_ggcg_em", lambda symbol="全部": pd.DataFrame([
            {"代码": "600519", "持股变动信息-增减": "减持", "持股变动信息-变动数量": 116.7, "公告日": recent},
            {"代码": "600519", "持股变动信息-增减": "增持", "持股变动信息-变动数量": 16.7, "公告日": recent},
            {"代码": "000001", "持股变动信息-增减": "减持", "持股变动信息-变动数量": 999.0, "公告日": recent},
        ]))
        monkeypatch.setattr(ak, "stock_dzjy_mrmx", lambda start_date, end_date: pd.DataFrame([
            {"交易日期": "2026-09-08", "证券代码": "600519", "成交价": 9.9, "成交额": 5e7},
        ]))
        monkeypatch.setattr(stock, "fetch_daily", lambda s, bars=60: pd.DataFrame([
            {"date": "2026-09-08", "close": 10.0},
        ]))
        out = llmtools.execute_tool("get_supply_shock", {}, snap())
        assert "解禁：未来90日 2.00 亿股" in out and "2026-10-15" in out
        assert "占总市值最高 1.5%" in out  # 0.015 → 1.5%（小数×100，防止小 100 倍）
        assert "增持 16.7 万股 / 减持 116.7 万股（净 -100.0 万股" in out
        assert "大宗交易：近30日 1 笔" in out and "-1.0%" in out  # 9.9/10.0-1

    def test_degrades_per_source(self, monkeypatch):
        cache._cache.clear()

        def boom(*a, **k):
            raise RuntimeError("接口挂了")

        monkeypatch.setattr(ak, "stock_restricted_release_queue_em", boom)
        monkeypatch.setattr(ak, "stock_ggcg_em", boom)
        monkeypatch.setattr(ak, "stock_dzjy_mrmx", lambda start_date, end_date: pd.DataFrame([
            {"交易日期": "2026-09-08", "证券代码": "600519", "成交价": 9.9, "成交额": 5e7},
        ]))
        out = llmtools.execute_tool("get_supply_shock", {}, snap())
        assert "大宗交易：近30日 1 笔" in out  # 单项降级不阻断


class TestHolderStats:
    def test_latest_quarter(self, monkeypatch):
        cache._cache.clear()
        monkeypatch.setattr(ak, "stock_zh_a_gdhs", lambda symbol: pd.DataFrame([
            {"代码": "600519", "股东户数-本次": 296404, "股东户数-上次": 243159,
             "股东户数-增减比例": 21.897, "股东户数统计截止日-本次": "2026-06-30",
             "户均持股数量": 4217.5},
        ]))
        out = llmtools.execute_tool("get_holder_stats", {}, snap())
        assert "296404 户" in out and "+21.9%" in out and "2026-06-30" in out

    def test_no_data(self, monkeypatch):
        cache._cache.clear()
        monkeypatch.setattr(ak, "stock_zh_a_gdhs", lambda symbol: pd.DataFrame(
            [{"代码": "000001", "股东户数-本次": 1, "股东户数-上次": 1, "股东户数-增减比例": 0.0,
              "股东户数统计截止日-本次": "2026-06-30", "户均持股数量": 1.0}]))
        out = llmtools.execute_tool("get_holder_stats", {}, snap())
        assert "无股东户数数据" in out


class TestMarginBalance:
    def test_sse_two_periods(self, monkeypatch):
        cache._cache.clear()
        monkeypatch.setattr(trading_days, "trade_dates", lambda: ("2026-09-09", "2026-09-10", "2026-09-11"))
        monkeypatch.setattr(ak, "stock_margin_detail_sse", lambda date: pd.DataFrame([
            {"信用交易日期": date, "标的证券代码": "600519", "融资余额": 20e8 + int(date[-2:]) * 1e8},
            {"信用交易日期": date, "标的证券代码": "601398", "融资余额": 99e8},
            {"信用交易日期": date, "标的证券代码": "510050", "融资余额": 1e9},
        ]))
        out = llmtools.execute_tool("get_margin_balance", {}, snap())
        assert "2026-09-11" in out and "+1.00 亿" in out  # 31-30 = 1亿
        # 回归：全市场表按日缓存后本地过滤，第二只股票不得读到第一只的缓存值
        out2 = llmtools.execute_tool("get_margin_balance", {}, snap("601398"))
        assert "99.00 亿" in out2 and "21.00 亿" not in out2

    def test_szse_symbol(self, monkeypatch):
        cache._cache.clear()
        monkeypatch.setattr(trading_days, "trade_dates", lambda: ("2026-09-10", "2026-09-11"))
        called = []

        def fake_szse(date):
            called.append(date)
            return pd.DataFrame([{"证券代码": "000001", "融资余额": 46.7e8}])

        monkeypatch.setattr(ak, "stock_margin_detail_szse", fake_szse)
        out = llmtools.execute_tool("get_margin_balance", {}, snap("000001"))
        assert all(d.startswith("2026") for d in called) and called  # 深市走 szse 接口
        assert "46.70 亿" in out


class TestCommodityTrend:
    def test_copper(self, monkeypatch):
        cache._cache.clear()
        closes = [70000.0 + i * 500 for i in range(20)]
        # futures_main_sina 内部走 py_mini_racer(V8)，生产路径已隔离到子进程，
        # 这里打桩 _ak_in_subprocess 返回其 JSON 约定（records 形态）
        rows = pd.DataFrame({"日期": [f"2026-08-{i + 1:02d}" for i in range(20)], "收盘价": closes})
        monkeypatch.setattr(llmtools, "_ak_in_subprocess", lambda expr, timeout=60: rows.to_json(orient="records", force_ascii=False))
        out = llmtools.execute_tool("get_commodity_trend", {"commodity": "铜"}, snap())
        assert "CU0" in out and "+13.6%" in out  # 79500/70000-1

    def test_unavailable(self, monkeypatch):
        cache._cache.clear()

        def boom(expr, timeout=60):
            raise RuntimeError("无此品种")

        monkeypatch.setattr(llmtools, "_ak_in_subprocess", boom)
        out = llmtools.execute_tool("get_commodity_trend", {"commodity": "黄金"}, snap())
        assert "不可得" in out


class TestV1Template:
    def test_supply_macro_item_present(self):
        from stock_monitor.analyzer import load_strategy

        assert "供给与宏观" in load_strategy("v1")
