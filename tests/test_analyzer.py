"""LLM 决策模块测试：不触网，mock LLM 调用与快照数据。"""
from datetime import datetime

import pytest

from tests.ai_reply import plan_reply as reply
from pydantic import ValidationError

from stock_monitor import analyzer
from stock_monitor.analyzer import (
    Decision,
    LLMError,
    format_context,
    load_strategy,
    parse_decision,
)


def fake_snapshot() -> dict:
    return {
        "stock": {
            "symbol": "600519",
            "name": "贵州茅台",
            "spot": {
                "code": "600519", "name": "贵州茅台", "price": 1290.88, "pct_change": -1.41,
                "change": -18.42, "open": 1305.01, "high": 1309.3, "low": 1286.68,
                "prev_close": 1309.3, "volume": 32226, "amount": 4168500462.0,
            },
            "indicators": {
                "date": "2026-09-09", "price": 1290.88, "pct_change_1d": -1.41, "pct_change_5d": -0.51,
                "ma5": 1309.01, "ma10": 1303.13, "ma20": 1305.17, "ma60": 1273.45, "ma_bullish": False,
                "macd_dif": 1.405, "macd_dea": 2.684, "macd_hist": -2.558, "macd_cross": None,
                "rsi14": 46.2, "volume_ratio": 1.28, "high_20d": 1355.29, "low_20d": 1272.83,
                "atr14": 23.5, "atr_pct": 1.82, "chip_dev": -3.5, "overhead_pct": 62.0, "vol_percentile": 68.5,
            },
            "industry": "白酒Ⅱ",
            "concepts": ["酿酒概念"],
            "board_today": {"code": "BK1277", "name": "白酒Ⅱ", "pct_change": -1.38, "up_count": 1, "down_count": 19},
            "fund_flow": [{"date": "2026-09-09", "main_net": -2.77e8, "small_net": -6.8e4,
                           "mid_net": 2.77e8, "big_net": -1.38e8, "huge_net": -1.39e8}],
            "news": [{"time": "2026-09-08 18:24:44", "title": "i茅台再调整规则"}],
            "board_news": [
                {"time": "2026-09-11 11:29:41", "title": "白酒板块回调", "content": "板块内多股跌超3%，资金流出明显。"},
                {"time": "2026-09-10 09:00:00", "title": "白酒批发价持平", "content": "飞天散瓶批价维稳。"},
            ],
        },
        "market": {
            "china": [{"code": "000001", "name": "上证指数", "price": 3951.51, "pct_change": 0.28,
                       "change": 10.96, "pct_change_5d": 0.26}],
            "overseas": [{"code": "DJIA", "name": "道琼斯", "price": 52436.06, "pct_change": -0.66,
                          "change": -350.01, "pct_change_5d": None}],
            "usdcny": {"name": "USDCNH", "price": 7.12, "pct_change": 0.05},
        },
    }


def fake_live_snapshot(monkeypatch):
    """仅实时分析测试固定交易时钟，历史测试沿用各自的回填日期。"""
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 9, 16, 30, tzinfo=tz)

    monkeypatch.setattr(analyzer, "datetime", Clock)
    monkeypatch.setattr(analyzer.trading_days, "trade_dates", lambda: ("2026-09-08", "2026-09-09"))
    snap = fake_snapshot()
    snap["stock"]["spot"]["quote_time"] = datetime.fromisoformat("2026-09-09T15:00:00+08:00").timestamp()
    return snap


def fake_pulse() -> dict:
    return {
        "news": [{"time": "2026-09-10 23:02:58", "title": "美国财政部回购操作", "summary": "最高规模60亿美元。"}],
        "southbound": {"date": "2026-09-10", "net_buy": 45.51},
        "margin": {"date": "2026-09-09", "rzye": 26193.9, "rzye_chg_5d": -13.4},
        "sentiment": {"date": "2026-09-10", "limit_up": 35, "max_lianban": 4, "limit_down": 11,
                     "breadth": {"up": 3200, "down": 1800, "activity": 9.5},
                     "prev_zt": {"date": "2026-09-10", "premium": -2.6, "red_rate": 35.0},
                     "zhaban": 12},
        "board_flow": {"top": [{"name": "印制电路板", "main_net": 30.17}],
                       "bottom": [{"name": "白酒", "main_net": -12.3}],
                       "total": -156.2},
        "rates": {"date": "2026-09-10", "cn10y": 1.76, "cn10y_chg_bp": 1.0,
                  "us10y": 4.18, "us10y_chg_bp": 8.0},
    }


class TestFormatContext:
    def test_contains_all_sections(self):
        text = format_context(fake_snapshot())
        for section in ["【个股】", "【技术指标】", "【板块】", "【资金】", "【大盘】", "【隔夜海外】", "【汇率】", "【个股新闻】"]:
            assert section in text

    def test_numbers_rendered(self):
        text = format_context(fake_snapshot())
        assert "1290.88" in text
        assert "-2.77亿" in text
        assert "-1.38%" in text

    def test_stat_enhancement_rendered(self):
        text = format_context(fake_snapshot())
        assert "ATR14 23.5（波动率 1.8%）" in text
        assert "收盘价较近120日量加权价 -3.5%（上方套牢量 62%）" in text
        assert "量能处近250个交易日 68 分位" in text  # 68.5 经 :.0f 舍入

    def test_missing_sections_marked(self):
        snap = fake_snapshot()
        snap["stock"]["fund_flow"] = None
        snap["stock"]["news"] = None
        snap["market"]["usdcny"] = None
        snap["market"]["china"] = []
        text = format_context(snap)
        assert "【资金】缺失" in text
        assert "【个股新闻】缺失" in text
        assert "【汇率】缺失" in text
        assert "【大盘】缺失" in text

    def test_pulse_sections_rendered(self):
        snap = fake_snapshot()
        snap["pulse"] = fake_pulse()
        text = format_context(snap)
        assert "【市场要闻】" in text and "美国财政部回购操作" in text
        assert "【南向资金】2026-09-10 港股通净买入 +45.51亿" in text
        assert "【两融】2026-09-09 融资余额 26193.9亿（5日变动 -13.4亿）" in text
        assert "【涨跌停情绪】2026-09-10 涨停 35 家（最高 4 连板），跌停 11 家" in text
        assert "全市场 涨3200家/跌1800家（活跃度 9.5%）" in text
        assert "昨日涨停今日平均溢价 -2.6%（翻红率 35%）" in text
        assert "今日炸板 12 家" in text
        assert "【行业板块资金】全行业主力合计 -156.20亿" in text
        assert "印制电路板 +30.17亿" in text
        assert "【利率】中10Y 1.76%（日变动 +1 bp） / 美10Y 4.18%（日变动 +8 bp）" in text

    def test_pulse_missing_marked(self):
        text = format_context(fake_snapshot())
        for sec in ["【市场要闻】缺失", "【南向资金】缺失", "【两融】缺失", "【涨跌停情绪】缺失", "【行业板块资金】缺失", "【利率】缺失"]:
            assert sec in text

    def test_news_content_excerpt_rendered(self):
        snap = fake_snapshot()
        snap["stock"]["news"] = [{"time": "2026-09-08 18:24:44", "title": "中报发布", "content": "净利润445亿。" * 30}]
        text = format_context(snap)
        assert "中报发布——" in text
        assert "净利润445亿。" in text
        assert "get_news_detail" in text  # 提示模型可查正文

    def test_board_news_rendered(self):
        text = format_context(fake_snapshot())
        assert "【板块新闻】" in text and "白酒板块回调" in text
        assert "09-11 11:29" in text  # MM-DD HH:MM 时间格式

    def test_board_news_missing_marked(self):
        snap = fake_snapshot()
        snap["stock"]["board_news"] = None
        text = format_context(snap)
        assert "【板块新闻】缺失" in text


class TestParseDecision:
    def test_plain_json(self):
        d = parse_decision('{"decision": "buy", "confidence": 0.7, "reasons": ["r"], "risks": [], "summary": "s"}')
        assert d.decision == "buy"

    def test_code_fence(self):
        text = '好的，分析如下：\n```json\n{"decision": "hold", "confidence": 0.5, "reasons": [], "risks": [], "summary": ""}\n```'
        assert parse_decision(text).decision == "hold"

    def test_surrounding_text(self):
        text = '结论 {"decision": "avoid", "confidence": 0.9, "reasons": [], "risks": [], "summary": ""} 以上'
        assert parse_decision(text).decision == "avoid"

    @pytest.mark.parametrize("bad", [
        '{"decision": "sell", "confidence": 0.5, "reasons": [], "risks": [], "summary": ""}',  # 非法枚举
        '{"decision": "buy", "confidence": 1.5, "reasons": [], "risks": [], "summary": ""}',  # 越界
        '没有任何JSON',
    ])
    def test_invalid_rejected(self, bad):
        with pytest.raises(LLMError):
            parse_decision(bad)


class TestStrategyTemplate:
    def test_v1_exists_and_has_placeholder(self):
        tpl = load_strategy("v1")
        assert "{context}" in tpl
        assert "buy|hold|avoid" in tpl

    def test_missing_version(self):
        with pytest.raises(LLMError):
            load_strategy("v999")

    def test_list_strategies_contains_v1(self):
        assert "v1" in analyzer.list_strategies()


class TestAnalyzeSnapshot:
    def test_end_to_end_with_mock_llm(self, monkeypatch):
        monkeypatch.setattr(
            analyzer, "chat_llm_agentic",
            lambda system, user, snapshot, **kw: (reply(confidence=0.55), []),
        )
        record = analyzer.analyze_snapshot(fake_live_snapshot(monkeypatch), "v1")
        assert record["decision"] == "hold"
        assert record["confidence"] == 0.55
        assert record["price_at_decision"] == 1290.88
        assert record["strategy_version"] == "v1"
        assert record["snapshot"]["tool_calls"] == []  # 调用轨迹入快照
        # prompt 中应包含格式化后的上下文
        captured = {}
        def capture(system, user, snapshot, **kw):
            captured["user"] = user
            return reply("buy"), [{"name": "get_kline_detail", "args": {}, "result": "..."}]
        monkeypatch.setattr(analyzer, "chat_llm_agentic", capture)
        record = analyzer.analyze_snapshot(fake_live_snapshot(monkeypatch), "v1")
        assert "【大盘】" in captured["user"]
        assert "600519" in captured["user"] or "贵州茅台" in captured["user"]
        assert record["snapshot"]["tool_calls"][0]["name"] == "get_kline_detail"

    def test_agentic_fallback_to_single_turn(self, monkeypatch):
        """服务商不支持 tools 时降级单轮：chat_llm 被调用并返回内容。"""
        def fake_post_chat(cfg, payload):
            if payload.get("tools"):
                raise LLMError("接口返回 400: tools not supported")
            return {"choices": [{"message": {"content": '{"decision": "avoid", "confidence": 0.8, "reasons": [], "risks": [], "summary": ""}'}}]}

        monkeypatch.setattr(analyzer, "_post_chat", fake_post_chat)
        monkeypatch.setattr(analyzer, "llm_config", lambda: {"base_url": "https://x", "api_key": "k", "model": "m", "timeout": 5})
        content, trace = analyzer.chat_llm_agentic("s", "u", fake_snapshot())
        assert content.startswith('{"decision"')
        assert trace == []

    def test_decision_model_validation(self):
        assert Decision(decision="buy", confidence=0.5).decision == "buy"
        with pytest.raises(ValidationError):
            Decision(decision="x", confidence=0.5)


class TestDecisionExtendedFields:
    def test_missing_position_is_unknown(self):
        d = parse_decision('{"decision": "hold", "confidence": 0.5, "reasons": [], "risks": [], "summary": ""}')
        assert d.suggested_position is None
        assert d.holding_period is None
        assert d.invalidation == ""

    def test_extended_fields_parsed(self):
        d = parse_decision(
            '{"decision": "buy", "confidence": 0.7, "reasons": [], "risks": [], "summary": "", '
            '"suggested_position": 0.3, "holding_period": "short", "invalidation": "跌破MA20"}'
        )
        assert d.suggested_position == 0.3
        assert d.holding_period == "short"
        assert d.invalidation == "跌破MA20"

    def test_invalid_holding_period_rejected(self):
        with pytest.raises(LLMError):
            parse_decision('{"decision": "buy", "confidence": 0.7, "reasons": [], "risks": [], "summary": "", "holding_period": "century"}')
