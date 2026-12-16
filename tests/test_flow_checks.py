"""资金断言以原始交易日为准，全程离线。"""
import pytest

from stock_monitor import decision
from stock_monitor.datasource import market

DAYS = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]
VALUES = [-1107527888, -372006864, -787126496, -1122873120, -172770288]


@pytest.fixture
def stock(monkeypatch):
    monkeypatch.setattr(market.history, "closed_days", lambda: DAYS)
    rows = [dict(date=d, main_net=x, source="东财", big_net=10000) for d, x in zip(DAYS, VALUES)]
    flow, summary = market._flows(rows, {}, DAYS[-1])
    return {"symbol": "600410", "fund_flow": flow, "flow_summary": summary}


def check(stock, sentence):
    data = dict(reasons=[], risks=[], summary=sentence, change_reason="", counterevidence="")
    return decision.isolate_unverified_flows(data, stock)


@pytest.mark.parametrize("sentence", [
    "主力连续5日净流出后，今日流出收窄",
    "板块弱势下个股主力连续5日净流出",
    "截至 2026-12-15 已核实连续 5 日主力净流出、合计 -35.62 亿元",
    "主力连续 5 日净流出、累计 -35.62 亿元未出现反转信号",
    "近5个交易日主力累计净流出35.62亿",
    "截至昨日主力连续4天净流出",
    "截至12月11日连续三日主力净流出",
    "主力连续净流出5天，今日净流出1.73亿元",
    "主力资金连续五日为净流出，合计356230.47万元",
    "主力净流出已连续五个交易日",
    "大单连续5日净流入",
    "若主力连续5日净流入，需再评估",
    "未能证实主力连续净流入",
    "资金净流入持续性待观察",
    "主力并非连续5日净流入",
    "持续下跌后个股今日主力净流出",
])
def test_supported(stock, sentence):
    assert not check(stock, sentence)


@pytest.mark.parametrize("sentence", [
    "主力连续5日净流出后，今日流出扩大",
    "截至昨日主力连续5日净流出",
    "截至12月11日连续四日主力净流出",
    "截至2025-12-15主力连续5日净流出",
    "主力连续五日净流出，合计-34.62亿元",
    "近5个交易日主力累计净流入35.62亿",
    "主力今日净流入1.73亿",
    "主力今日净流出1.71亿元",
    "主力今日净流出+1.73亿元",
    "今日主力净额1.73亿元",
    "今日主力净流出17277亿元",
    "主力连续净流入5天",
    "资金净流入具有持续性",
    "板块主力连续5日净流出",
    "大单连续5日净流出",
    "北向资金连续5天净流出",
    "个股主力连续5日净流出，但今日转为流入",
    "若未来改善，但主力今天净流入",
    "主力未连续流入，但今日净流入",
])
def test_pending(stock, sentence):
    assert check(stock, sentence) == ["summary"]


def test_archived_numeric_references_are_independent(stock):
    stock["board_today"] = dict(date=DAYS[-1], source="东财板块行情", main_net=-3535880960)
    stock["fund_flow"][-1].update(huge_net=-13042320, big_net=-159727968, small_net=427724960)
    sector = "所属 IT服务Ⅱ 当日 board_pct 为 -2.21%，22 家上涨、111 家下跌；行业主力净额 -35.36 亿元、在全行业中排名 128/128"
    individual = "当日 main_net_yuan 为 -172770288.0（超大单 -0.13 亿元、大单 -1.60 亿元），小单 +4.28 亿元"
    assert not check(stock, sector)
    assert not check(stock, individual)
    for num in ("-172770288.0", "-0.13", "-1.60", "+4.28"):
        assert check(stock, individual.replace(num, "+0.77")), num
    assert check(stock, sector.replace("-35.36", "-1.73"))
    assert check(stock, "行业主力连续2日净流出")
    stock["board_today"]["date"] = DAYS[-2]
    assert check(stock, sector)


@pytest.mark.parametrize("sentence", [
    "主力已连续5日净流入，未来可能回落",
    "主力连续5日净流入可能是错觉",
    "主力连续5日净流入后风险依然存在",
    "当日主力净流出1.77亿元后可能继续下跌",
    "主力连续5日净流入未能改善股价",
    "截至12月14日，主力连续5日净流出",
    "主力净流出1.73亿元且大单净流出",
    "主力资金连续5日净流出（累计-35.00亿元）",
    "主力连续5日净流出，今日净流出（1.99亿元）",
    "主力今日净流出17777",
    "主力净流出已持续6日",
    "连续5日主力每天净流出35.62亿",
    "主力净流出1.73亿元，累计净流出99.00亿元",
])
def test_compound_false_claims(stock, sentence):
    assert check(stock, sentence)


def test_sanitized_and_field_specific(stock):
    data = dict(reasons=["正常", "主力连续7天净流入 private-token"], summary="行业主力净流入")
    data.update(risks=[], counterevidence="", change_reason="")
    details = []
    assert decision.isolate_unverified_flows(data, stock, details=details) == ["reasons", "summary"]
    assert data["reasons"] == ["正常"]
    assert {"calendar", "board"} == {i["code"] for i in details}
    assert "private-token" not in str(details)
    assert "35.62" in data["summary"] and "17277.03" in decision.flow_instructions(stock)


def test_numerical_conflicts_and_missing_days(stock):
    rows = stock["fund_flow"]
    assert market._flows(rows, {"f62": -10000}, DAYS[-1]) == (None, None)
    assert market._flows(rows + [rows[-1]], {}, DAYS[-1]) == (None, None)
    stock["fund_flow"][2]["main_net"] = None
    assert check(stock, "主力连续5天净流出")
    assert not check(stock, "主力连续两日净流出")
    assert "连续 2 日" in decision.flow_fact(stock)
    stock["fund_flow"][-1]["symbol"] = "000001"
    assert check(stock, "主力今日净流出")


def test_aggregate_is_not_daily(stock):
    stock["fund_flow"][2]["main_net"] = 1
    assert not check(stock, "近五日累计净流出")
    for text in ("近五日主力均净流出", "近五个交易日主力都净流出",
                 "主力已连出5天", "主力净流出连续五天", "主力连续5日净流出"):
        assert check(stock, text), text


def test_details_reconcile_signed_yuan_and_dates(stock):
    from stock_monitor.flow_checks import Evidence
    evidence = Evidence(stock)
    issue, = evidence.check("主力连续5日净流出，累计净流出34.62亿元")
    assert issue["code"] == "amount"
    assert issue["reported_amount"] == -3462000000
    assert issue["actual_amount"] == sum(VALUES)
    assert issue["end_date"] == DAYS[-1] and issue["days"] == 5
    old, = evidence.check("截至2025年12月15日主力连续5天净流出")
    assert old["end_date"] == "2025-12-15" and old["days"] == 5
    assert "actual_amount" not in old
    gap, = evidence.check("截至昨日主力连续5日净流出")
    assert gap["end_date"] == DAYS[-2]
    conflict, = evidence.check("截至12月14日主力连续两天净流入")
    assert conflict["conflict_date"] == DAYS[2]
    assert conflict["actual_amount"] == VALUES[2]
    assert conflict["end_date"] == DAYS[3]


def test_stale_calendar_not_bridged(stock, monkeypatch):
    monkeypatch.setattr(market.history, "closed_days", lambda: DAYS[:-2])
    rows, info = market._flows(stock["fund_flow"], {}, DAYS[-1])
    assert len(rows) == 1 and info["streak"] == -1
    assert not info["continuous"]


def test_count_days_and_raw_sign(stock):
    stock["fund_flow"][1]["main_net"] = 5000
    assert not check(stock, "近5个交易日中有4日主力净流出")
    assert check(stock, "近5个交易日中有3日主力净流出")
    assert check(stock, "主力净额持续为正")
    assert not check(stock, "主力连续三日净额为负")


def test_combined_qualifiers_do_not_erase_daily_test(stock):
    stock["fund_flow"][2]["main_net"] = 10000
    assert not check(stock, "主力近5日累计净流出27.75亿")
    assert check(stock, "主力连续5日净流出累计27.75亿")
    assert check(stock, "截至昨日12月15日主力净流出")
    assert check(stock, "截至12月14日主力今日净流出")
    assert not check(stock, "截至昨日12月14日主力净流出")
    assert check(stock, "近5日中主力合计净流出+27.75亿元")
