"""市场脉动采集测试：mock akshare / em，不触网。"""
import pandas as pd

from stock_monitor import cache, trading_days
from stock_monitor.datasource import em, market


class FakeAk:
    """覆盖 market_pulse 各子源的 akshare 依赖。"""

    def stock_info_global_em(self):
        stamp = market.datetime.now(market.local.CN)
        return pd.DataFrame([
            {"标题": "央行降准", "摘要": "下调存款准备金率。", "发布时间": stamp.isoformat(), "链接": ""},
            {"标题": "美CPI超预期", "摘要": "通胀回落不及预期。", "发布时间": (stamp-market.timedelta(hours=1)).isoformat(), "链接": ""},
        ])

    def stock_hsgt_fund_flow_summary_em(self):
        return pd.DataFrame([
            {"交易日": "2026-09-10", "资金方向": "北向", "成交净买额": 0.0},
            {"交易日": "2026-09-10", "资金方向": "南向", "成交净买额": 42.6},
            {"交易日": "2026-09-10", "资金方向": "南向", "成交净买额": 2.9},
        ])

    def stock_margin_account_info(self):
        return pd.DataFrame([
            {"日期": f"2026-09-0{d}", "融资余额": 26200.0 + d}
            for d in (4, 5, 6, 7, 8, 9)
        ])

    def stock_zt_pool_em(self, date):
        return pd.DataFrame([
            {"代码": "000978", "名称": "桂林旅游", "连板数": 4, "炸板次数": 1},
            {"代码": "002790", "名称": "瑞尔特", "连板数": 3, "炸板次数": 0},
        ])

    def stock_zt_pool_dtgc_em(self, date):
        return pd.DataFrame([{"代码": "x", "名称": "y"}])

    def stock_market_activity_legu(self):
        return pd.DataFrame([
            {"item": "上涨", "value": 3200.0},
            {"item": "下跌", "value": 1800.0},
            {"item": "活跃度", "value": "9.5%"},  # 真实接口为带 % 字符串
        ])

    def stock_zt_pool_previous_em(self, date):
        return pd.DataFrame([
            {"代码": "000978", "涨跌幅": 3.0},
            {"代码": "002790", "涨跌幅": -1.0},
        ])

    def stock_zt_pool_zbgc_em(self, date):
        return pd.DataFrame([{"代码": f"x{i}"} for i in range(7)])

    def bond_zh_us_rate(self):
        return pd.DataFrame([
            {"日期": "2026-09-10", "中国国债收益率10年": 1.75, "美国国债收益率10年": 4.10},
            {"日期": "2026-09-11", "中国国债收益率10年": 1.76, "美国国债收益率10年": 4.18},
        ])


def patch_sources(monkeypatch):
    cache._cache.clear()
    monkeypatch.setattr(market, "ak", FakeAk())
    monkeypatch.setattr(trading_days, "trade_dates", lambda: ("2026-09-10", "2026-09-11"))
    monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-09-11")
    monkeypatch.setattr(em, "industry_fund_flow", lambda: [
        {"code": "BK1", "name": "半导体", "pct_change": 2.0, "main_net": 5e8, "main_pct": 3.0, "leader": "甲"},
        {"code": "BK2", "name": "白酒", "pct_change": -1.0, "main_net": -2e8, "main_pct": -1.5, "leader": "乙"},
    ])


def test_market_pulse_full(monkeypatch):
    patch_sources(monkeypatch)
    pulse = market.market_pulse()
    assert pulse["news"][0]["title"] == "央行降准"
    assert pulse["southbound"]["net_buy"] == 45.5  # 沪+深南向合计
    assert pulse["margin"]["rzye"] == 26209.0 and pulse["margin"]["rzye_chg_5d"] == 5.0
    assert pulse["sentiment"]["limit_up"] == 2 and pulse["sentiment"]["max_lianban"] == 4
    assert pulse["board_flow"]["total"] == 3.0
    assert pulse["board_flow"]["top"][0]["name"] == "半导体"
    # 情绪扩展（提示词 D）：涨跌家数 / 昨涨停溢价 / 炸板
    assert pulse["sentiment"]["breadth"] == {"up": 3200, "down": 1800, "activity": 9.5}
    assert pulse["sentiment"]["prev_zt"] == {"date": "2026-09-10", "premium": 1.0, "red_rate": 50.0}
    assert pulse["sentiment"]["zhaban"] == 7
    # 利率（提示词 G）
    assert pulse["rates"] == {
        "date": "2026-09-11", "cn10y": 1.76, "cn10y_chg_bp": 1.0,
        "us10y": 4.18, "us10y_chg_bp": 8.0,
    }


def test_market_pulse_degrades_per_source(monkeypatch):
    """单个子源失败降级 None，不阻断其他维度。"""
    cache._cache.clear()

    class BrokenAk(FakeAk):
        def stock_hsgt_fund_flow_summary_em(self):
            raise RuntimeError("接口挂了")

        def stock_margin_account_info(self):
            raise RuntimeError("接口挂了")

        def stock_market_activity_legu(self):
            raise RuntimeError("接口挂了")

    monkeypatch.setattr(market, "ak", BrokenAk())
    monkeypatch.setattr(trading_days, "trade_dates", lambda: ("2026-09-10", "2026-09-11"))
    monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-09-11")
    monkeypatch.setattr(em, "industry_fund_flow", lambda: [])
    pulse = market.market_pulse()
    assert pulse["southbound"] is None
    assert pulse["margin"] is None
    assert pulse["board_flow"] is None
    assert pulse["news"] is not None  # 其余维度不受影响
    # 情绪扩展项独立降级，基础项不受影响
    assert pulse["sentiment"]["breadth"] is None
    assert pulse["sentiment"]["limit_up"] == 2
    assert pulse["sentiment"]["zhaban"] == 7


class TestHaltedToday:
    def test_filters_by_symbol_and_window(self, monkeypatch):
        cache._cache.clear()
        monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-09-11")

        class Ak:
            def stock_tfp_em(self, date):
                return pd.DataFrame([
                    {"代码": "600519", "停牌时间": "2026-09-10", "预计复牌时间": "2026-09-15"},
                    {"代码": "000002", "停牌时间": "2026-09-20", "预计复牌时间": "NaT"},  # 尚未停牌
                    {"代码": "000003", "停牌时间": "2026-09-01", "预计复牌时间": "2026-09-05"},  # 已复牌
                    {"代码": "000004", "停牌时间": "2026-09-01", "预计复牌时间": "NaT"},  # 连续停牌中
                ])

        monkeypatch.setattr(market, "ak", Ak())
        assert market._halted_today("600519") is True
        assert market._halted_today("000002") is False
        assert market._halted_today("000003") is False
        assert market._halted_today("000004") is True
        assert market._halted_today("600000") is False

    def test_source_failure_degrades_false(self, monkeypatch):
        cache._cache.clear()
        monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-09-11")

        class Ak:
            def stock_tfp_em(self, date):
                raise RuntimeError("接口挂了")

        monkeypatch.setattr(market, "ak", Ak())
        assert market._halted_today("600519") is False


class TestIndustryNews:
    def test_strips_roman_suffix_for_search(self, monkeypatch):
        cache._cache.clear()
        queried = {}

        class Ak:
            def stock_news_em(self, symbol):
                queried["kw"] = symbol
                return pd.DataFrame([
                    {"发布时间": market.datetime.now(market.local.CN).isoformat(), "新闻标题": "板块回调", "新闻内容": "多股跌超3%。"},
                ])

        monkeypatch.setattr(market, "ak", Ak())
        rows = market._industry_news("白酒Ⅱ")
        assert queried["kw"] == "白酒"  # 搜索词去 Ⅱ 后缀
        assert rows[0]["title"] == "板块回调"
        assert len(rows[0]["content"]) <= 300

    def test_failure_degrades_none(self, monkeypatch):
        cache._cache.clear()

        class Ak:
            def stock_news_em(self, symbol):
                raise RuntimeError("接口挂了")

        monkeypatch.setattr(market, "ak", Ak())
        assert market._industry_news("白酒") is None
