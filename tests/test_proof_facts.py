"""引用目录和量价语义离线回归。"""

import pytest

from stock_monitor import analyzer
from tests.ai_reply import plan_reply, replay_text, reply
from tests.test_analyzer import fake_live_snapshot


def result(monkeypatch, **fields):
    snap = fake_live_snapshot(monkeypatch)
    stock = snap["stock"]
    stock.update(symbol="002472", name="样例")
    stock["spot"].update(code="002472", price=45.25)
    stock["indicators"].update(price=45.25, ma5=42.91, ma10=41.73, ma20=39.90, ma60=39.52)
    raw = {
        "anchors": {"price": 45.25, "ma20": 39.9},
        "reasons": ["报价45.25元", "20日均线39.9元"],
        "invalid_if": {"kind": "close_below", "price": 35},
        **fields,
    }
    return replay_text(monkeypatch, snap, reply(**raw))


@pytest.mark.parametrize(
    "summary",
    [
        "股价20日区间高位震荡",
        "股价5日涨幅较大",
        "股价20日均线位于价格下方",
        "股价近20日震荡，现价在MA20上方",
        "股价3%波动仍属正常",
        "股价约5％的波动需注意",
        "股价高于20日均线，若后续低于MA20则需重估",
        "MA20较前日上行2.5%",
    ],
)
def test_period_is_not_price(monkeypatch, summary):
    assert result(monkeypatch, summary=summary)["summary"] == summary


@pytest.mark.parametrize(
    "summary",
    [
        "股价20元",
        "股价45.26元",
        "股价20日均线位于价格上方",
        "现价低于MA20",
        "MA20高于价格",
        "当前报价41.73元，若走强再评估",
    ],
)
def test_value_and_relation_conflicts_still_fail(monkeypatch, summary):
    with pytest.raises(analyzer.LLMError) as error:
        result(monkeypatch, summary=summary)
    assert error.value.diagnostics["fact_details"][0]["field"] == "summary"


def test_catalog_bound_references_render_and_remain_replayable(monkeypatch):
    from stock_monitor import ai_facts

    fields = {
        "reasons": ["[fact:price]，动能有待观察", "[fact:ma20]，需跟踪支撑"],
        "summary": "[fact:price]高于[fact:ma20]",
    }
    record = result(monkeypatch, **fields)
    assert record["summary"] == "现价45.25元高于20日均线39.9元"
    audit = record["snapshot"]["audit"]
    assert len(audit["fact_refs"]) == 4
    assert {x["id"] for x in audit["fact_refs"]} == {"price", "ma20"}
    assert all("2026-09-09" in x["text"] for x in audit["fact_refs"])
    audit["fact_refs"][0]["text"] = "INJECTED"
    assert "INJECTED" not in str(ai_facts.audit_refs(record["snapshot"], 45.25))
    good = [{"field": "summary", "id": "price"}, {"field": "summary", "id": "ma20"}]
    assert result(monkeypatch, summary=fields["summary"], fact_refs=good)["decision"] == "hold"


@pytest.mark.parametrize(
    "bad",
    [
        {"summary": "[fact:ma20]高于[fact:price]"},
        {"summary": "[fact:ma20]，但现价41.73元"},
        {"summary": "[fact:price]亿元"},
        {"summary": "股价为[fact:ma20]"},
        {"summary": "[fact:invalid]"},
        {"summary": "[fact:market_net]"},
        {"summary": "[fact:price]", "fact_refs": [{"id": "ma20", "field": "summary"}]},
        {"summary": "[fact:price]", "fact_refs": [{"id": "price", "field": "reasons"}]},
        {"summary": "[fact:price]", "fact_refs": [{"id": "price", "field": "summary", "value": 50}]},
        {"summary": "[fact:price]", "fact_refs": [{"id": "price", "field": "summary", "unit": "%"}]},
        {"summary": "[fact:price]", "fact_refs": [{"id": "price", "field": "summary", "day": "2025-09-01"}]},
        {
            "summary": "[fact:price]",
            "fact_refs": [{"id": "price", "field": "summary", "subject": "所属行业"}],
        },
        {"summary": "[fact:price]", "anchors": {"price": 44.22, "ma20": 39.9}},
        {"summary": "[fact:price]", "reasons": []},
        {"summary": "[fact:price]", "counterevidence": ""},
    ],
)
def test_bad_references_never_relax_original_gates(monkeypatch, bad):
    with pytest.raises(analyzer.LLMError) as err:
        result(monkeypatch, **bad)
    assert err.value.draft is None


def test_draft_revalidates_bound_ids_and_native_confidence(monkeypatch):
    from stock_monitor import ai_contract

    with pytest.raises(analyzer.LLMError) as err:
        result(monkeypatch, confidence="65%", summary="[fact:price]高于[fact:ma20]")
    draft = err.value.draft
    assert set(draft["context"]["fact_catalog"]) == {"price", "ma20"}
    assert ai_contract.revalidate(draft, {"confidence": 0.65}) == {"confidence": 0.65}
    with pytest.raises(analyzer.LLMError):
        ai_contract.revalidate(draft, {"confidence": "65%"})
    draft["context"]["fact_catalog"]["price"]["value"] = 44
    with pytest.raises(analyzer.LLMError):
        ai_contract.revalidate(draft, {"confidence": 0.65})


def test_diagnostic_never_copies_untrusted_text(monkeypatch):
    from stock_monitor import ai_facts

    with pytest.raises(analyzer.LLMError) as err:
        result(monkeypatch, summary="现价45.25低于MA20，private-unsafe-data")
    details = err.value.diagnostics["fact_details"]
    assert details == [
        {
            "field": "summary",
            "category": "relation",
            "key": "price",
            "actual": 45.25,
            "other_key": "ma20",
            "other_actual": 39.9,
            "relation": "lt",
        }
    ]
    assert "private-unsafe-data" not in str(err.value.diagnostics)
    assert "低于" in ai_facts.describe(details[0])
    assert "private" not in str(
        ai_facts.clean_details([{**details[0], "key": "private", "actual": "private"}])
    )


def test_catalog_retains_subjects_dates_and_amount_precision(monkeypatch):
    from stock_monitor import ai_facts, flow_sources

    snapshot = {
        "stock": {
            "evidence_day": "2026-12-15",
            "symbol": "600410",
            "industry": "IT服务Ⅱ",
            "board_today": {
                "date": "2026-12-15",
                "source": "东财",
                "name": "IT服务Ⅱ",
                "main_net": -3535880960,
            },
            "extra_evidence": ["2026-09-30 累计经营现金净额 -5.855亿", "2027-03-31 累计经营现金净额 9.999亿"],
        },
        "pulse": {
            "board_flow": {
                "date": "2026-12-15",
                "source": "东财",
                "total": -182.5,
                "top": [{"name": "半导体", "main_net": 43.25}],
            }
        },
    }
    snapshot["stock"] = flow_sources.with_sources(snapshot)
    table = ai_facts.catalog(snapshot, {"price": 10.48})
    assert table["industry_net"]["value"] == -3535880960
    assert table["market_net"]["value"] == -18250000000
    assert table["top_1"]["value"] == 4325000000
    assert table["operating_20260930"]["value"] == -585500000
    assert "operating_20270331" not in table
    assert all(item["unit"] == "元" for item in table.values())
    assert (
        len(
            {
                table[k]["subject"]
                for k in ("price", "industry_net", "market_net", "top_1", "operating_20260930")
            }
        )
        == 5
    )
    assert "2026-09-30" in ai_facts.prompt(table)


@pytest.mark.parametrize(
    "summary",
    [
        "MA50与股价不同步",
        "MA100位置偏高",
        "MA200与股价仍待确认",
        "120日均线为30.20元",
        "MA20上扬3%，股价高于20日均线",
        "股价5个交易日涨幅3.5%",
        "股价20天区间整理",
        "报价45.25元，MA20 39.90元",
        "股价45.25元，高于MA20（39.90元）",
    ],
)
def test_period_boundaries(monkeypatch, summary):
    assert result(monkeypatch, summary=summary)["decision"] == "hold"


def test_live_reuse_account_only_through_full_snapshot(monkeypatch, tmp_db):
    import copy

    from stock_monitor import db
    from stock_monitor.datasource import history, market

    snap = fake_live_snapshot(monkeypatch)
    today = "2026-09-09"
    dates = ["2026-09-03", "2026-09-04", "2026-09-07", "2026-09-08", today]
    monkeypatch.setattr(history, "closed_days", lambda: dates)
    monkeypatch.setattr(db, "now", lambda: today + " 16:30:00")
    stock = snap["stock"]
    stock.update(evidence_day=today, fund_flow=None, flow_summary=None)
    stock["spot"]["source"] = "腾讯"
    prev = copy.deepcopy(snap)
    rows = [
        {
            "date": d,
            "main_net": -1000000,
            "big_net": -1000000,
            "huge_net": 0,
            "small_net": 1000000,
            "mid_net": 0,
            "source": "东财历史资金流",
        }
        for d in dates
    ]
    prev["stock"]["fund_flow"], prev["stock"]["flow_summary"] = market._flows(rows, {}, today)
    prev["audit"] = {"quality": "partial", "asof": today}
    with db.get_db() as conn:
        conn.execute(
            "INSERT INTO analyses(id,symbol,decision,strategy_version,created_at,snapshot,source) VALUES (359,'600519','pending','v1',?,?,'live')",
            (today + " 16:05:00", db.dumps(prev)),
        )
    monkeypatch.setattr(analyzer, "full_snapshot", lambda _: snap)
    captured = []

    def model(system, user, *a, **kw):
        captured.append(user)
        return plan_reply(second="main_streak_5_neg"), []

    monkeypatch.setattr(analyzer, "chat_llm_agentic", model)
    data = analyzer._prepare_analysis("600519", "v1", [])
    assert data["snapshot"]["stock"]["flow_reuse"]["analysis_id"] == 359
    assert data["snapshot"]["stock"]["flow_summary"]["streak"] == -5
    assert data["decision"] == "hold"
    assert (
        len(captured) == 1
        and "非实时" in captured[0]
        and "#359" in captured[0]
        and "main_total" in captured[0]
    )
    assert not snap["stock"]["fund_flow"]


def test_symbol_mismatch_stops_before_reuse_and_model(monkeypatch, tmp_db):
    from stock_monitor import retained_flows

    monkeypatch.setattr(analyzer, "full_snapshot", lambda _: fake_live_snapshot(monkeypatch))
    monkeypatch.setattr(retained_flows, "restore", lambda *a: pytest.fail("不应复用"))
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **kw: pytest.fail("不应请求模型"))
    with pytest.raises(analyzer.LLMError):
        analyzer._prepare_analysis("002472", "v1", [])


@pytest.mark.parametrize(
    "summary",
    [
        "现价45.25低于20日均线39.9，可能回落",
        "现价45.25低于20日均线39.9，明日若反弹则再看",
        "股价45.25元，比MA20低6%",
        "20日均线较现价高约5%",
        "2025-01-01 [fact:price]",
    ],
)
def test_later_hypotheticals_do_not_override_current_facts(monkeypatch, summary):
    with pytest.raises(analyzer.LLMError):
        result(monkeypatch, summary=summary)
