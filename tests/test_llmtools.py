"""LLM 工具模块测试：mock 数据源，不触网。"""
import pandas as pd

from stock_monitor import llmtools
from stock_monitor.datasource import em


def snap(news=None, industry="白酒Ⅱ"):
    return {
        "stock": {
            "symbol": "600519",
            "name": "贵州茅台",
            "industry": industry,
            "news": news if news is not None else [
                {"time": "2026-09-08 18:24:44", "title": "中报净利下滑", "content": "净利润445.17亿元，同比下降1.95%，直销渠道承压。"},
            ],
        },
    }


class TestRunToolLoop:
    def test_no_tool_call_returns_directly(self):
        post_fn = lambda msgs, tools: {"content": "最终结论"}
        text, trace = llmtools.run_tool_loop(snap(), post_fn, [])
        assert text == "最终结论"
        assert trace == []

    def test_tool_call_executed_and_traced(self, monkeypatch):
        monkeypatch.setattr(llmtools, "execute_tool", lambda name, args, s: "工具结果文本")
        seq = [
            {"tool_calls": [{"id": "c1", "function": {"name": "get_news_detail", "arguments": '{"index": 1}'}}]},
            {"content": "结论"},
        ]
        messages = []
        text, trace = llmtools.run_tool_loop(snap(), lambda m, t: seq.pop(0), messages)
        assert text == "结论"
        assert trace == [{"name": "get_news_detail", "args": {"index": 1}, "result": "工具结果文本"}]
        # 消息序列：助手 tool_calls 消息 + tool 结果消息
        assert messages[0]["tool_calls"][0]["id"] == "c1"
        assert messages[1] == {"role": "tool", "tool_call_id": "c1", "content": "工具结果文本"}

    def test_max_rounds_forces_final_answer(self, monkeypatch):
        monkeypatch.setattr(llmtools, "execute_tool", lambda name, args, s: "r")
        calls = {"n": 0}

        def post_fn(msgs, tools):
            if tools is None:  # 收尾轮
                return {"content": "被强制收尾"}
            calls["n"] += 1
            return {"tool_calls": [{"id": f"c{calls['n']}", "function": {"name": "get_kline_detail", "arguments": "{}"}}]}

        text, trace = llmtools.run_tool_loop(snap(), post_fn, [])
        assert text == "被强制收尾"
        assert len(trace) == 6  # 6 轮上限


class TestExecuteTool:
    def test_news_detail(self):
        out = llmtools.execute_tool("get_news_detail", {"index": 1}, snap())
        assert "445.17亿元" in out

    def test_news_detail_out_of_range(self):
        out = llmtools.execute_tool("get_news_detail", {"index": 5}, snap())
        assert "越界" in out

    def test_unknown_tool(self):
        assert "未知工具" in llmtools.execute_tool("hack", {}, snap())

    def test_board_fund_flow_default_industry(self, monkeypatch):
        from stock_monitor import cache
        cache._cache.clear()
        monkeypatch.setattr(em, "all_boards", lambda: {"白酒Ⅱ": {"code": "BK1", "name": "白酒Ⅱ", "pct_change": 1.0}})
        monkeypatch.setattr(em, "industry_fund_flow", lambda: [
            {"code": "BK2", "name": "半导体", "pct_change": 2.0, "main_net": 5e8, "main_pct": 3.1, "leader": "甲"},
            {"code": "BK1", "name": "白酒Ⅱ", "pct_change": 1.0, "main_net": 3e8, "main_pct": 2.5, "leader": "乙"},
        ])
        out = llmtools.execute_tool("get_board_fund_flow", {}, snap())
        assert "白酒Ⅱ" in out and "+3.00亿" in out and "2/2" in out

    def test_peer_comparison(self, monkeypatch):
        from stock_monitor import cache
        cache._cache.clear()
        monkeypatch.setattr(em, "all_boards", lambda: {"白酒Ⅱ": {"code": "BK1", "name": "白酒Ⅱ", "pct_change": 1.0}})
        monkeypatch.setattr(em, "board_constituents", lambda code, limit=8: [
            {"symbol": "000858", "name": "五粮液", "price": 120.0, "pct_change": 3.2, "main_net": 2e8},
            {"symbol": "600519", "name": "贵州茅台", "price": 1290.0, "pct_change": 1.1, "main_net": 1e8},
        ])
        out = llmtools.execute_tool("get_peer_comparison", {}, snap())
        assert "行业第 2/2 名" in out and "五粮液 +3.2%" in out

    def test_kline_detail(self, monkeypatch):
        from stock_monitor.datasource import stock
        rows = [{"date": f"2026-0{1 + i // 28}-{1 + i % 28:02d}", "open": 10 + i * 0.1,
                 "close": 10.2 + i * 0.1, "high": 10.5 + i * 0.1, "low": 9.9 + i * 0.1,
                 "volume": 1000.0 + i * 10} for i in range(40)]
        monkeypatch.setattr(stock, "fetch_daily", lambda s, bars=60: pd.DataFrame(rows))
        out = llmtools.execute_tool("get_kline_detail", {"window": 60}, snap())
        assert "近60日统计" in out and "区间涨幅" in out

    def test_lhb_info_filters_by_symbol(self, monkeypatch):
        import akshare as ak

        from stock_monitor import cache, trading_days
        cache._cache.clear()
        monkeypatch.setattr(trading_days, "trade_dates", lambda: ("2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11"))
        monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-09-11")
        monkeypatch.setattr(ak, "stock_lhb_detail_em", lambda start_date, end_date: pd.DataFrame([
            {"代码": "600519", "上榜日": "2026-09-09", "解读": "2家机构买入", "龙虎榜净买额": 1.5e8},
            {"代码": "000001", "上榜日": "2026-09-10", "解读": "知名游资席位", "龙虎榜净买额": -3e7},
        ]))
        out = llmtools.execute_tool("get_lhb_info", {}, snap())
        assert "600519" in out and "+1.50亿" in out and "2家机构买入" in out
        assert "知名游资" not in out  # 其他股票的记录被过滤

    def test_lhb_info_no_record(self, monkeypatch):
        import akshare as ak

        from stock_monitor import cache, trading_days
        cache._cache.clear()
        monkeypatch.setattr(trading_days, "trade_dates", lambda: ("2026-09-10", "2026-09-11"))
        monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-09-11")
        monkeypatch.setattr(ak, "stock_lhb_detail_em", lambda start_date, end_date: pd.DataFrame([
            {"代码": "000001", "上榜日": "2026-09-10", "解读": "x", "龙虎榜净买额": 0.0},
        ]))
        assert "近10日未上榜" in llmtools.execute_tool("get_lhb_info", {}, snap())
