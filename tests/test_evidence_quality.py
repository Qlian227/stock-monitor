import json
from datetime import datetime

import pandas as pd
import pytest

from stock_monitor import cache, llmtools
from stock_monitor.datasource import em, history, listings, local, market, stock


def test_local_evidence_despite_broken_profile(monkeypatch):
    cache.invalidate()
    stamp = int(datetime(2026, 12, 11, 15, tzinfo=local.CN).timestamp())
    monkeypatch.setattr(stock, "fetch_spot", lambda _: {"quote_time": stamp})
    monkeypatch.setattr(stock, "closed_daily", lambda *a, **kw: None)
    monkeypatch.setattr(em, "stock_profile", lambda _: 1 / 0)
    monkeypatch.setattr(em, "fund_flow", lambda *a, **kw: None)
    monkeypatch.setattr(market, "_halted_today", lambda _: False)
    monkeypatch.setattr(market, "stock_news", lambda _: None)
    monkeypatch.setattr(market, "_industry_news", lambda _: None)
    monkeypatch.setattr(history, "closed_days", lambda: ["2026-12-11"])
    row = dict(f12="600519", f14="甲", f100="白酒Ⅱ", f62=83, f124=stamp, f2=10, f20=100)
    monkeypatch.setattr(listings, "market_snapshot", lambda: {"date": "2026-12-11", "rows": [row]})
    monkeypatch.setattr(
        listings, "board_quotes", lambda: [dict(row, f12="BK1", f14="白酒Ⅱ", f3=1, level="2")]
    )
    s = market.stock_context("600519")
    assert s["board_today"]["date"] == "2026-12-11"
    assert s["flow_summary"]["total"] == 83
    assert not s["flow_summary"]["continuous"]
    assert s["fund_flow"][0]["big_net"] is None
    cache.invalidate()


def test_discontinuous_stale_and_future_flows(monkeypatch):
    dates = ["2026-12-09", "2026-12-10", "2026-12-11"]
    monkeypatch.setattr(history, "closed_days", lambda: dates.copy())
    rows = [dict(date=d, main_net=i, source="东财") for i, d in enumerate(dates, 1)]
    assert market._flows(rows, {}, dates[-1])[1]["continuous"]
    assert not market._flows(rows[::2], {}, dates[-1])[1]["continuous"]
    assert market._flows(rows[:2], {}, dates[-1])[1] is None
    assert market._flows(rows, {}, dates[1])[1]["total"] == 3


def test_only_recent_news_with_dates():
    def article(day):
        return {"发布时间": day, "新闻标题": day, "新闻链接": "https://example.org"}

    data = pd.DataFrame([article(d) for d in ["2026-01-02", "2026-12-13", "2026-12-11", "2026-12-11"]])
    result = market._recent_news(data, 5, 600, datetime(2026, 12, 12, tzinfo=local.CN))
    assert len(result) == 1 and result[0]["title"] == "2026-12-11" and result[0]["url"]


def test_forecast_rejects_expired(monkeypatch):
    cache.invalidate()
    monkeypatch.setattr(
        llmtools,
        "_quarter_data",
        lambda *a: pd.DataFrame(
            [{"股票代码": "600519", "报告期": "2020-06-30", "公告日期": "2020-07-02", "预告类型": "首亏"}]
        ),
    )
    assert "首亏" not in llmtools._earnings_forecast("600519")
    cache.invalidate()


def test_tools_dedup_errors_and_keep_complete_replay(monkeypatch):
    hits = []

    def call(name, args, snap):
        hits.append(name)
        return "无财务摘要数据" if "fundamental" in name else "结果" * 500

    monkeypatch.setattr(llmtools, "execute_tool", call)
    seq = ["get_fundamental_snapshot"] * 3 + ["get_kline_detail"] * 3
    requests = [{"id": str(i), "function": {"name": name, "arguments": "{}"}} for i, name in enumerate(seq)]
    turns = [{"tool_calls": requests}, {"content": "结束"}]
    messages = []
    _, trace = llmtools.run_tool_loop({}, lambda m, t: turns.pop(0), messages)
    assert len(hits) == 2
    assert [t["ok"] for t in trace] == [False] * 3 + [True] * 3
    assert [t["result"] for t in trace] == [m["content"] for m in messages if m.get("role") == "tool"]
    assert len(trace[-1]["result"]) == 1000


def test_tool_quota_invalid_args_and_errors(monkeypatch):
    hits = []

    def call(name, args, snap):
        hits.append(name)
        raise RuntimeError("do-not-disclose")

    monkeypatch.setattr(llmtools, "execute_tool", call)
    args = ["{", "[]", '{"index":false}'] + [json.dumps({"index": n}) for n in range(1, 13)]
    calls = [
        {"id": str(i), "function": {"name": "get_news_detail", "arguments": a}} for i, a in enumerate(args)
    ]
    _, trace = llmtools.run_tool_loop(
        {}, lambda m, t: {"tool_calls": calls} if t else {"content": "结束"}, []
    )
    assert len(hits) == 6 and len(trace) == len(calls)
    assert all(not t["ok"] and "do-not-disclose" not in t["result"] for t in trace)


def test_valuation_no_shares_falls_back_to_cap(monkeypatch):
    from tests.test_fundamental_tools import fake_abstract_df

    cache.invalidate()
    cache.store("fundamental:600519", 600, fake_abstract_df())
    monkeypatch.setattr(em, "stock_spot", lambda s: {"total_shares": "-"})
    data = {"stock": {"symbol": "600519", "market_cap": 2e12, "evidence_day": "2026-12-11"}}
    result = llmtools.execute_tool("get_valuation_percentile", {}, data)
    assert "PE-TTM" in result and "未计算历史分位" in result and "2026-12-11" in result
    cache.invalidate()


@pytest.mark.parametrize("code,net", [("600519", "NaN"), ("000001", "1")])
def test_flows_reject_other_symbols_and_non_finite(monkeypatch, code, net):
    monkeypatch.setattr(em._client, "get", lambda *a, **kw: 1 / 0)
    monkeypatch.setattr(
        em,
        "_get",
        lambda *a, **kw: {"data": {"market": 1, "code": code, "klines": [f"2026-12-11,{net},1,2,3,4"]}},
    )
    assert em.fund_flow("600519") is None


def test_flow_conflict_excluded():
    day = "2026-12-11"
    assert market._flows([{"date": day, "main_net": -100}], {"f62": 100}, day) == (None, None)


def test_undated_sector_excluded(monkeypatch):
    cache.invalidate()
    monkeypatch.setattr(em, "industry_fund_flow", lambda: [dict(name="白酒Ⅱ", main_net=1)])
    out = llmtools._board_fund_flow("白酒Ⅱ", {"stock": {"symbol": "600519"}})
    assert "缺失" in out
    cache.invalidate()


def test_publication_cutoff_preserves_only_known_past_sources():
    now = datetime(2026, 12, 11, 10, tzinfo=local.CN)
    times = ["2026-12-11 10:00:01", "2026-12-11 09:59:59", "10:00", None, "2020-01-03", "2026-12-11"]
    rows = [dict(time=t, title="甲", source="新闻源") for t in times]
    data = {
        "stock": {
            "spot": {"quote_time": now.timestamp()},
            "news": rows,
            "board_news": rows,
            "board_today": {"date": "2026-12-10"},
            "fund_flow": [{"date": "2026-12-10", "main_net": 7}],
        },
        "pulse": {"news": rows},
    }
    result = market.verified_publications(data, now)
    assert result["stock"]["board_today"] is None and result["stock"]["fund_flow"] is None
    assert result["pulse"]["news"] == result["stock"]["news"] == result["stock"]["board_news"] == rows[1:2]
    assert len(data["stock"]["news"]) == 6


def test_forecast_ignores_undated_future_and_already_disclosed(monkeypatch):
    cache.invalidate()
    monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-10-15")
    cache.store("fundamental:600519", 60, pd.DataFrame(columns=["20260930"]))
    rows = [
        dict(股票代码="600519", 报告期=r, 公告日期=d, 预告类型="预增")
        for r, d in [("2026-09-30", "2026-10-01"), ("2026-12-31", "2026-10-16"), ("2026-12-31", None)]
    ]
    monkeypatch.setattr(llmtools, "_quarter_data", lambda *a: pd.DataFrame(rows))
    assert "预增" not in llmtools._earnings_forecast("600519")
    cache.invalidate()


def test_notice_cannot_come_from_future(monkeypatch):
    cache.invalidate()
    monkeypatch.setattr("stock_monitor.db.today", lambda: "2026-12-11")
    monkeypatch.setattr(market.ak, "stock_restricted_release_queue_em", lambda **kw: None)
    monkeypatch.setattr(llmtools, "_blocks", lambda *a: 1 / 0)
    monkeypatch.setattr(
        llmtools,
        "_holder_changes",
        lambda *a: pd.DataFrame(
            [
                {
                    "代码": "600519",
                    "公告日": "2026-12-12",
                    "持股变动信息-增减": "减持",
                    "持股变动信息-变动数量": 9999,
                }
            ]
        ),
    )
    assert "9999" not in llmtools._supply_shock("600519")
    cache.invalidate()


def test_index_and_forex_require_source_time():
    now = datetime(2026, 12, 11, 10, tzinfo=local.CN)
    rows = [{"quote_time": now.timestamp() + delta, "source": "东财"} for delta in (1, -1, -86400)]
    data = {
        "stock": {"spot": {"quote_time": now.timestamp()}},
        "market": {"china": rows + [{}], "overseas": rows + [{}], "usdcny": rows[0]},
        "pulse": {"sentiment": {"date": "2026-12-12", "limit_up": 99}},
    }
    result = market.verified_publications(data, now)
    assert result["market"]["china"] == rows[1:2]
    assert result["market"]["overseas"] == rows[1:]
    assert result["market"]["usdcny"] is None
    assert result["pulse"]["sentiment"] is None


def test_anonymous_stock_cannot_provide_shares(monkeypatch):
    from tests.test_fundamental_tools import fake_abstract_df

    cache.invalidate()
    cache.store("fundamental:600519", 600, fake_abstract_df())
    monkeypatch.setattr(em, "stock_spot", lambda _: {"code": "000001", "total_shares": 123})
    ctx = dict(evidence_day="2026-12-11", market_cap=1000)
    from stock_monitor.datasource import kline

    monkeypatch.setattr(kline, "fetch_kline", lambda *a, **kw: 1 / 0)
    assert "未计算历史分位" in llmtools._valuation_percentile("600519", ctx)
    cache.invalidate()
