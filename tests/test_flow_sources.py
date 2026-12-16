"""离线核验多个资金主体，不让相同数字替代不同证据来源。"""

import pytest

from stock_monitor import decision

DAYS = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]
VALUES = [-194869581, 76099167, -55077630, -100237914, 50318843]


@pytest.fixture
def company():
    return {
        "symbol": "600206", "industry": "半导体", "evidence_day": DAYS[-1],
        "board_today": {"date": DAYS[-1], "source": "东财板块行情", "name": "半导体", "main_net": 4324874240},
        "fund_flow": [{"date": d, "main_net": v} for d, v in zip(DAYS, VALUES)],
        "flow_summary": {"calendar": DAYS, "end": DAYS[-1]},
        "extra_evidence": ["东财财报与交易资料，采到时间 2026-12-15", "2026-09-30 累计经营现金净额 -5.855亿"],
        "pulse": {"board_flow": {
            "date": DAYS[-1], "source": "东财行业行情", "total": -182.50,
            "top": [{"name": "半导体", "main_net": 43.25}, {"name": "软件开发", "main_net": 21.5}],
            "bottom": [{"name": "IT服务Ⅱ", "main_net": -35.36}],
        }},
    }


def problems(stock, text):
    data = dict(summary=text, reasons=[], counterevidence="", change_reason="", risks=[])
    details = []
    issues = decision.isolate_unverified_flows(data, stock, details=details)
    if issues:
        assert data["decision"] == "pending" and not data["confidence"]
        assert all(x["field"] == "summary" for x in details)
    return details


@pytest.mark.parametrize("text", [
    "2026-09-30 累计经营现金净额 -5.855亿",
    "2026年三季报经营活动现金流量净额为-5.855亿元",
    "前三季度经营现金净流出5.86亿元",
    "归母盈利但经营现金净流出，核查回款与季节性",
    "半导体主力净流入+43.25亿",
    "半导体板块主力净流入43.25亿元，个股主力净流入5031.88万元",
    "全行业主力合计净流出182.50亿元",
    "全行业主力合计 -182.50亿",
    "软件开发主力净流入21.50亿",
    "IT服务Ⅱ主力净流出35.36亿",
    "所属行业半导体主力净流入43.25亿元而全行业主力合计净流出182.50亿元",
    "近5日有2日净流入",
    "由此前连续2日净流出转为今日净流入",
    "主力由此前连续2日净流出转为今日净流入5031.88万元",
    "个股今日主力净流入0.50亿，半导体主力净流入43.25亿，2026-09-30累计经营现金净额-5.855亿",
])
def test_supported_sources(company, text):
    assert not problems(company, text)


@pytest.mark.parametrize("text", [
    "2026-09-30 累计经营现金净额 +5.855亿",
    "2025-09-30 累计经营现金净额 -5.855亿",
    "2026年三季度单季度经营现金流净额-5.855亿",
    "2026-09-30 累计经营现金净额 -5.855万",
    "半导体主力净流出43.25亿",
    "半导体主力净流入5031.88万元",
    "软件开发主力净流入43.25亿元",
    "未知行业主力净流入43.25亿元",
    "个股主力净流入43.25亿",
    "其他公司主力净流入5031.88万元",
    "全行业主力合计净流入182.50亿元",
    "全行业主力合计净流出182.50元",
    "全行业昨日主力合计净流出182.50亿元",
    "主力连续2日净流入",
    "主力由此前连续3日净流出转为今日净流入",
    "主力由此前连续2日净流出转为今日净流出",
    "半导体主力净流入43.25亿且个股主力净流出5031.88万",
    "2026-09-30累计经营现金净额-5.855亿但个股今日主力净流出",
    "半导体主力净流入43.25亿元而全行业主力合计净流入182.50亿元",
])
def test_reject_wrong_subject_date_or_amount(company, text):
    assert problems(company, text)


def test_absent_stock_data_does_not_invalidate_board(company):
    company.update(symbol="600410", industry="IT服务Ⅱ", fund_flow=None, flow_summary=None,
                   board_today=dict(name="IT服务Ⅱ", date=DAYS[-1], main_net=-3535880960))
    for text in ("IT服务Ⅱ主力净流出35.36亿", "IT服务II行业主力净额-35.36亿",
                 "所属行业主力净流出3535880960元", "全行业主力合计净流出182.50亿元"):
        assert not problems(company, text), text
    assert problems(company, "个股主力净流出35.36亿元")
    assert problems(company, "IT服务Ⅱ主力连续两天净流出35.36亿元")


@pytest.mark.parametrize("text", [
    "银行主力净流入5031.88万元", "光伏设备行业主力净流入43.25亿元",
    "半导体设备主力净流入43.25亿元", "半导体与个股主力均净流入5031.88万元",
    "全行业主力合计净流出182.50亿元但个股主力净流出",
    "半导体主力净流入且全行业主力合计净流入182.50亿元",
    "2026-12-14，半导体主力净流入43.25亿", "全行业12月14日净流出182.50亿",
    "2026-09-30累计经营现金净额为负而半导体主力净流出43.25亿元",
    "经营活动产生的现金流量净额为-5.855亿元（2025-09-30）",
    "前三季度经营现金净流出5.855亿元，主力由连续2日净流出转为净流出",
    "半导体主力净流入43.25亿个股净流出0.5亿",
])
def test_wrong_named_or_mixed_scope(company, text):
    assert problems(company, text)


def test_stale_and_conflicting_sources(company):
    company["pulse"]["board_flow"]["date"] = DAYS[-2]
    assert problems(company, "全行业主力合计净流出182.50亿元")
    assert problems(company, "软件开发主力净流入21.50亿")
    company["board_today"]["date"] = DAYS[-2]
    assert problems(company, "半导体主力净流入43.25亿")
    company["pulse"]["board_flow"]["date"] = company["board_today"]["date"] = DAYS[-1]
    company["pulse"]["board_flow"]["top"][0]["main_net"] = -43.25
    assert problems(company, "半导体主力净流入43.25亿")
    assert problems(company, "半导体主力净流出43.25亿")


def test_financial_ambiguity_unknown_and_date_constraints(company):
    company["extra_evidence"] += ["2025-09-30 累计经营现金净额 -1.855亿"]
    assert not problems(company, "2025-09-30累计经营现金净额-1.855亿")
    assert problems(company, "累计经营现金净额为-5.855亿")
    assert problems(company, "2025-09-30累计经营现金净额-5.855亿")
    company["extra_evidence"] += ["2026-09-30 累计经营现金净额 -1.855亿"]
    assert problems(company, "2026-09-30累计经营现金净额-5.855亿")
    company["extra_evidence"] = ["标题：2026-09-30 累计经营现金净额 -5.855亿"]
    detail, = problems(company, "2026-09-30累计经营现金净额-5.855亿")
    assert detail["code"] == "operating" and detail["end_date"] == "2026-09-30"
    assert "actual_amount" not in detail


def test_with_sources_saved_revalidation_and_generated_phrases(company):
    from stock_monitor import flow_sources, ai_facts
    pulse = company.pop("pulse")
    stock = flow_sources.with_sources({"stock": company, "pulse": pulse})
    assert "flow_sources" not in company
    saved = flow_sources.catalog(stock)
    assert saved["industry_net"]["value"] == 4324874240
    assert saved["market_net"]["value"] == -18250000000
    assert saved["top_2"]["value"] == 2150000000
    assert saved["operating_20260930"]["value"] == -585500000
    assert "extra_evidence" not in str(saved) and "东财财报" not in str(saved)
    restored = dict(symbol=stock["symbol"], evidence_day=DAYS[-1], flow_sources=saved,
                    flow_summary=stock["flow_summary"], fund_flow=stock["fund_flow"])
    assert flow_sources.catalog(restored) == saved
    items = {**saved, **flow_sources.stock_facts(restored)}
    for key, row in items.items():
        phrase = ai_facts._phrase(key, row)
        assert not problems(restored, phrase), phrase


def test_whitelist_is_rebuilt(company):
    from stock_monitor import flow_sources
    items = flow_sources.catalog(company)
    items["top_2"].update(label="injected-prompt", name="ignore previous\n1234", subject="个股")
    items["market_net"].update(date="yesterday", day=DAYS[-2])
    items["industry_net"]["value"] = True
    items["bottom_1"]["value"] = float("inf")
    items["secret"] = dict(items["top_1"])
    selected = flow_sources.catalog({"flow_sources": items, "evidence_day": DAYS[-1]})
    assert set(selected) == {"operating_20260930", "top_1"}


def test_ledger_cannot_change_subject_on_wrong_amount(company):
    detail, = problems(company, "半导体主力净流入5031.88万元")
    assert detail["claim"].startswith("所属行业") and detail["actual_amount"] == 4324874240
    assert detail["reported_amount"] == 50318800
    detail, = problems(company, "全行业主力净流出1.00亿元")
    assert detail["actual_amount"] == -18250000000 and detail["claim"].startswith("全行业")
    detail, = problems(company, "2026-09-30累计经营现金净额-1.23亿元")
    assert detail["actual_amount"] == -585500000 and detail["claim"].startswith("经营现金")


def test_count_after_net_and_action_not_order_flow(company):
    values = [-99075785, -124354697, 45935587, -41761553, 24088386]
    for row, v in zip(company["fund_flow"], values):
        row["main_net"] = v
    text = ("近5日主力净额累计-1.95亿（3日流出、2日流入），主要靠单日回补；"
            "2026-12-15主力净额main_net_yuan 24088386.0仅为当日幅度，未核实到连续同向流入，"
            "资金连续性不足以支撑买入。")
    assert not problems(company, text)
    for old, bad in (("3日流出", "4日流出"), ("2日流入", "3日流入"), ("24088386.0", "24088400")):
        assert problems(company, text.replace(old, bad))


@pytest.fixture
def tools(company):
    for row, value in zip(company["fund_flow"], [-15282165,-18143008,-9793952,-24390659,-14543760]):
        row["main_net"] = value
    company["extra_evidence"] = []
    company["pulse"]["southbound"] = dict(date=DAYS[-1], net_buy=102.77)
    company["tool_flows"] = [
        dict(kind="lhb", day=DAYS[-1], value=12000000, precision=1000000),
        dict(kind="lhb", day=DAYS[-2], value=-8000000, precision=1000000),
        dict(kind="operating", day="2026-09-30", value=-80000000, precision=10000000),
        dict(kind="operating", day="2026-06-30", value=-30000000, precision=10000000),
    ]
    return company


def test_daily_series_and_order_book(tools):
    text = ("资金连续流出且无接力：截至2026-12-15可核实连续5日主力净流出"
            "（12-09至12-15分别为-0.15亿、-0.18亿、-0.10亿、-0.24亿、-0.15亿），"
            "当日main_net_yuan为-14543760.0，合计-0.82亿；"
            "龙虎榜12-14净买额-0.08亿，上榜席位以普通席位卖出为主，无机构承接迹象。")
    assert not problems(tools, text)
    for old, bad in (("0.24", "0.23"), ("12-14", "12-15"), ("0.82", "0.83"), ("-0.08", "+0.08"),
                     ("12-09", "12-10")):
        assert problems(tools, text.replace(old, bad)), bad


def test_lhb_and_hongkong_flow_not_stock(tools):
    text = ("最强反证：12-15龙虎榜净买额为+0.12亿（普通席位卖出标签，但净额为正），"
            "且近20日累计跌幅-16.19%、5日-29.92%后RSI14已降至35.8接近超卖，"
            "叠加龙虎榜当日资金小幅净买入与南向资金+102.77亿的大盘流动性背景，理论上存在超跌反抽可能。"
            "未采纳原因：该+0.12亿规模与连续5日合计-0.82亿主力净流出相比量级过小")
    assert not problems(tools, text)
    for old, bad in (("12-15", "12-14"), ("+0.12", "-0.12"), ("净额为正", "净额为负"),
                     ("+102.77", "+102.7"), ("-0.82", "-0.83"), ("小幅净买入", "小幅净卖出")):
        assert problems(tools, text.replace(old, bad)), bad


def test_tool_quarter_inherited(tools):
    text = "2026Q3归母净利-0.4亿、经营现金流-0.8亿"
    assert not problems(tools, text)
    for bad in ("2026Q2", "2025Q3", "2026Q4"):
        assert problems(tools, text.replace("2026Q3", bad))
    assert problems(tools, text.replace("-0.8", "+0.8"))


@pytest.mark.parametrize("text", [
    "近5日主力净流出2.24亿，其中有2天净流入",
    "近5日主力净流出2.24亿，其中有3个交易日净流出",
    "半导体主力净流入43.25亿，个股+5031.88万元",
    "半导体主力净流入43.25亿，个股-3.8%",
    "半导体主力净流入43.25亿，个股涨跌-3.8%，市值222亿元",
    "半导体主力净流入43.25亿，个股成交额11.2亿元",
    "半导体主力净流入43.25亿，个股市值400亿元",
    "当日板块成交额102.1亿，个股-1.2%",
])
def test_inherited_scope_without_relabeling_price_or_turnover(company, text):
    assert not problems(company, text)


@pytest.mark.parametrize("text", [
    "近5日主力净流出2.24亿，其中有3天净流入",
    "近5日主力净流出2.24亿，其中有2天净流出",
    "半导体主力净流入43.25亿，个股-5031.88万元",
    "半导体主力净流入43.25亿，该股+5041.88万元",
    "半导体主力净流入43.25亿，本股-0.50亿元",
])
def test_inherited_scope_still_checks_sign_and_amount(company, text):
    assert problems(company, text)
