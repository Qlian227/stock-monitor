"""新协议的全入口、反例、最小草稿和来源口径回归。"""

import json
from copy import deepcopy
from typing import get_args

import pytest

from stock_monitor import (
    ai_contract,
    ai_facts,
    ai_plan,
    ai_quality,
    analyzer,
    decision,
    flow_checks,
    jobs,
)
from stock_monitor import research_evidence as evidence
from stock_monitor import research_views as views
from tests.ai_reply import plan_reply, reply
from tests.test_analyzer import fake_live_snapshot

DAY = "2026-09-09"
CHANGE = {
    "previous": "hold",
    "current": "buy",
    "basis": "price_gt_ma20",
    "why": "C1",
}


def sample():
    stock = {
        "symbol": "002472",
        "industry": "汽车零部件",
        "evidence_day": DAY,
        "indicators": {"date": DAY, "price": 45.25, "ma20": 39.9, "volume_ratio": 1.14},
        "fund_flow": [
            {"date": DAY, "source": "东财", "main_net": 154207884, "mid_net": -5178736}
        ],
        "board_today": {
            "name": "汽车零部件",
            "source": "东财",
            "date": DAY,
            "main_net": 1197669376,
        },
        "pulse": {"board_flow": {"date": DAY, "total": -182.5}},
    }
    return {
        "stock": stock,
        "previous": {
            "id": 355,
            "decision": "hold",
            "price_at_decision": 45.25,
            "created_at": DAY + " 15:23:23",
        },
    }


def valid(**changes):
    base = json.loads(
        plan_reply(
            "buy",
            relation="price_gt_ma20",
            second="volume_ratio",
            change_reason=CHANGE,
            entry={"kind": "close_above", "price": 47, "valid_days": 3},
            invalid_if={"kind": "close_below", "price": 42},
        )
    )
    base["reasons"][0].update(facts=["price_gt_ma20", "industry_net_pos"], view="V1")
    base["reasons"][1].update(facts=["main_net_yuan_pos", "volume_ratio"], view="V6")
    base["risks"][0].update(facts=["market_net_neg", "mid_net_neg"], view="V17")
    base["counterevidence"].update(facts=["mid_net_neg"], view="V14")
    return {**base, **changes}


def check(plan, snap=None, cfg=None):
    snap = snap or sample()
    values = decision.anchors(snap["stock"], 45.25)
    text = plan if isinstance(plan, str) else json.dumps(plan, ensure_ascii=False)
    return ai_plan.checked(
        text,
        snap,
        values,
        [],
        "v1",
        cfg or {"model": "offline"},
        asof=DAY,
        quote_time=DAY,
        prompt_hash=analyzer.prompt_hash("v1"),
    )


def test_live_protocol_and_native_schema(monkeypatch):
    data = fake_live_snapshot(monkeypatch)
    monkeypatch.setattr(
        analyzer, "chat_llm_agentic", lambda *a, **kw: (plan_reply(), [])
    )
    record = analyzer.analyze_snapshot(data)
    audit = record["snapshot"]["audit"]
    assert (
        audit["contract"] == "evidence_v2"
        and audit["diagnostics"]["missing_fields"] == []
    )
    assert audit["quality"] == "verified" and audit["anchors"] == {
        "price": 1290.88,
        "ma20": 1305.17,
    }
    assert "低于" in record["reasons"][0] and audit["claims"][0]["relation"] == "lt"
    schema = ai_contract.response_format("json_schema")["json_schema"]["schema"]
    assert (
        "anchors" not in schema["properties"]
        and schema["additionalProperties"] is False
    )
    assert schema["properties"]["reasons"]["items"]["$ref"].endswith("Point")
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **kw: (reply(), []))
    with pytest.raises(decision.LLMError):
        analyzer.analyze_snapshot(data)


def test_fact_subjects_relations_and_change():
    result, audit = check(valid())
    assert result.decision == "buy" and result.confidence == 0.6
    assert "汽车零部件所属行业主力净额 +1197669376元" in result.reasons[0]
    assert "全行业主力合计 -182.50亿元" in result.risks[0]
    assert (
        "中单净额 -5178736元" in result.risks[0]
        and "主力净额 +154207884元" in result.reasons[1]
    )
    assert (
        "由观望调整为有条件关注" in result.change_reason
        and "高于" in result.change_reason
    )
    assert audit["why"] == "趋势权重上升"
    assert all(
        row["days"] and all(d == DAY for d in row["days"]) for row in audit["claims"]
    )


@pytest.mark.parametrize(
    "wrong",
    [
        "price_lt_ma20",
        "price_eq_ma20",
        "main_net_yuan_neg",
        "main_20260908_pos",
        "mid_net_pos",
        "industry_net_neg",
        "market_net_pos",
        "main_streak_2_pos",
        "main_total_pos",
        "lhb_20260909_pos",
        "operating_20260930_neg",
        "main_net_yuan_zero",
        "untrusted_fake",
        "price_gt_previous",
    ],
)
def test_wrong_id_is_hard_failure(wrong):
    plan = valid()
    plan["risks"][0]["facts"] = [wrong]
    with pytest.raises(decision.LLMError) as caught:
        check(plan)
    assert caught.value.draft is None and wrong not in str(caught.value)
    assert "方向不符" in jobs.classify_error(str(caught.value))


@pytest.mark.parametrize(
    "bad",
    [
        {"previous": "avoid"},
        {"current": "hold"},
        {"basis": "price"},
        {"basis": "price_lt_ma20"},
        {"basis": "industry_net_pos"},
        {"why": "C5"},
        {"why": "没有变化"},
        {"why": "由回避转为观望"},
        {"extra": "anything"},
    ],
)
def test_bad_transition_is_never_a_repairable_gap(bad):
    with pytest.raises(decision.LLMError) as caught:
        check(valid(change_reason={**CHANGE, **bad}))
    assert caught.value.draft is None


@pytest.mark.parametrize(
    "field",
    ["summary", "anchors", "fact_refs", "entry_trigger", "invalidation", "untrusted"],
)
def test_unstructured_facts_cannot_bypass_protocol(field):
    with pytest.raises(decision.LLMError) as caught:
        check(valid(**{field: "主力连续流出，现价低于均线，private_untrusted"}))
    assert caught.value.draft is None and "private_untrusted" not in str(caught.value)


@pytest.mark.parametrize("field", ["reasons", "risks", "counterevidence"])
def test_prose_cannot_override_verified_subjects(field):
    p = valid()
    pt = p[field] if field == "counterevidence" else p[field][0]
    pt["view"] = "全行业中汽车零部件主力净流出"
    with pytest.raises(decision.LLMError):
        check(p)


@pytest.mark.parametrize(
    "prior,current,why",
    [
        ("avoid", "buy", "C1"),
        ("hold", "buy", "C3"),
        ("buy", "avoid", "C5"),
        ("hold", "avoid", "C6"),
        ("avoid", "hold", "C4"),
        ("buy", "hold", "C7"),
    ],
)
def test_all_changes_and_price_pair(prior, current, why):
    snap = sample()
    snap["previous"].update(decision=prior, price_at_decision=44.0)
    plan = valid(
        decision=current,
        change_reason={
            "previous": prior,
            "current": current,
            "why": why,
            "basis": "price_gt_previous",
        },
    )
    if current != "buy":
        for key in ["entry", "suggested_position", "holding_period"]:
            del plan[key]
    result, audit = check(plan, snap)
    assert "上次同策略报价 44.0元" in result.change_reason
    assert audit["claims"][-1]["previous_price"] == 44


@pytest.mark.parametrize("conf", ["65%", "0.65", None, True, 100, -1])
def test_draft_repair_never_uses_prose_or_changes_evidence(conf, tmp_db):
    with pytest.raises(decision.LLMError) as error:
        check(valid(confidence=conf, change_reason=None))
    d = error.value.draft
    assert d["fields"] == ["confidence", "change_reason"]
    d = ai_quality._private(d, "002472", "offline", "v1")
    assert "price_gt_ma20" in ai_contract.repair_prompt(d)[1]
    patch = {"confidence": 0.65, "change_reason": CHANGE}
    result = ai_contract.revalidate(d, patch)
    assert "高于" in result["change_reason"] and result["confidence"] == 0.65
    for bad in (
        {"confidence": True},
        {"change_reason": "价格在均线之上"},
        {"change_reason": {**CHANGE, "basis": "price_lt_ma20"}},
        {"entry": None},
    ):
        with pytest.raises(decision.LLMError):
            ai_contract.revalidate(d, {**patch, **bad})
    d["context"]["fund_flow"][0]["mid_net"] = 123
    with pytest.raises(decision.LLMError):
        ai_contract.revalidate(d, patch)


@pytest.mark.parametrize(
    "corrupt", ["duplicate", "extra", "malformed", "array", "nan", "trailing"]
)
def test_strict_single_json(corrupt):
    text = json.dumps(valid())
    bad = {
        "duplicate": '{"confidence":0.8,' + text[1:],
        "extra": text + text,
        "malformed": text[:-2],
        "array": "[" + text + "]",
        "nan": text.replace("0.6", "NaN"),
        "trailing": text + "注释",
    }
    with pytest.raises(decision.LLMError):
        check(bad[corrupt])


@pytest.mark.parametrize(
    "prior,possible", [(1, True), (0, False), (-1, False), (None, False)]
)
def test_calendar_streak_never_uses_cumulative_direction(prior, possible):
    snap = sample()
    s = snap["stock"]
    s["flow_summary"] = {"calendar": ["2026-09-07", "2026-09-08", DAY]}
    s["fund_flow"][:0] = [
        {"date": "2026-09-07", "main_net": -2},
        {"date": "2026-09-08", "main_net": prior},
    ]
    _, claims = evidence.build(snap, decision.anchors(s, 45.25))
    assert ("main_streak_2_pos" in claims) == possible
    assert ("main_total_pos" in claims) == (prior is not None)
    assert "main_streak_3_pos" not in claims


@pytest.mark.parametrize(
    "bad", ["foreign", "duplicate", "stale", "concept", "industry", "board_date"]
)
def test_conflicting_sources_are_unavailable(bad):
    snap = sample()
    s = snap["stock"]
    if bad == "foreign":
        s["fund_flow"][0]["code"] = "600206"
    if bad == "duplicate":
        s["fund_flow"].append(deepcopy(s["fund_flow"][0]))
    if bad == "stale":
        s["fund_flow"][0]["date"] = "2026-09-08"
    if bad == "concept":
        s["board_today"]["level"] = "concept"
    if bad == "industry":
        s["board_today"]["name"] = "其他行业"
    if bad == "board_date":
        s["board_today"]["date"] = "2026-09-08"
    with pytest.raises(decision.LLMError):
        check(valid(), snap)


def test_direction_zero_tiny_and_old_text_controls():
    snap = sample()
    stock = snap["stock"]
    ev = flow_checks.Evidence(stock)
    for good, bad in (
        ("全行业中汽车零部件主力净流入", "全行业中汽车零部件主力净流出"),
        ("中单净额为负，净流入主要来自主力", "中单净额为负，净流出主要来自主力"),
    ):
        assert not ev.check(good) and ev.check(bad)
    for value, sign in ((0, "zero"), (1, "pos"), (-1, "neg")):
        stock["fund_flow"][0]["main_net"] = value
        _, claims = evidence.build(snap, decision.anchors(stock, 45.25))
        assert f"main_net_yuan_{sign}" in claims
        assert "0.00亿" not in flow_checks.signed_amount(value)
    assert "RSI14 59.9" in ai_facts._phrase(
        "rsi14", {"label": "RSI14", "value": 59.9, "unit": "点"}
    )


def test_dictionary_matches_wire_and_no_duplicate_reasons():
    for kind, render in [
        (views.Watch, views.WATCH_LABELS),
        (views.View, views.VIEW_LABELS),
        (views.Why, views.WHY_LABELS),
    ]:
        assert set(get_args(kind)) == set(render)
    plan = valid()
    plan["reasons"][1] = plan["reasons"][0]
    with pytest.raises(decision.LLMError):
        check(plan)


@pytest.mark.parametrize(
    "url,model,expected",
    [
        ("https://api.deepseek.com", "deepseek-flash", "json_object"),
        ("https://api.deepseek.com/chat/completions", "deepseek-flash", "json_object"),
        ("https://api.deepseek.com.example", "deepseek-flash", "off"),
        ("https://api.deepseek.com", "custom", "off"),
    ],
)
def test_output_default_only_for_verified_provider(
    tmp_db, monkeypatch, url, model, expected
):
    monkeypatch.setattr(
        ai_quality, "_config", lambda: {"base_url": url, "model": model}
    )
    assert ai_quality.mode() == expected
    ai_quality.set_mode("off")
    assert ai_quality.mode() == "off"


@pytest.mark.parametrize(
    "invalid,code",
    [
        ({"facts": ["price"], "view": "private-untrusted"}, "enum"),
        ({"facts": ["price"] * 4, "view": "V24"}, "too_long"),
        ({"facts": [], "view": "V24"}, "too_short"),
        (
            {"facts": ["price"], "view": "V24", "private-untrusted": False},
            "unexpected",
        ),
        ({"facts": ["price"]}, "missing"),
        ({"facts": 1, "view": "V24"}, "shape"),
    ],
)
def test_safe_subfield_diagnostics(invalid, code):
    from stock_monitor import ai_diagnostics

    p = valid()
    p["reasons"][0] = invalid
    with pytest.raises(decision.LLMError) as err:
        ai_diagnostics.collect(check, p)
    assert err.value.diagnostics["fact_details"] == [
        {"field": "reasons", "category": code}
    ]
    assert "private-untrusted" not in str(err.value.diagnostics)


@pytest.mark.parametrize("wrong", ["收盘确认", "V10", "W9", 1, True, "W1 收盘确认"])
def test_watch_is_a_closed_typed_choice(wrong):
    assert set(views.WATCH_LABELS.values()) == set(views.WATCHES)
    with pytest.raises(decision.LLMError):
        check(valid(watch=wrong))
    result, audit = check(valid(watch="W8"))
    assert audit["watch"] == "业绩兑现" and "财报" in result.summary


@pytest.mark.parametrize(
    "invalid", ["V25", "V0", "W2", "C2", "分歧加大", "V1 延续潜力", 1, False]
)
def test_precise_distinct_code_sets(invalid):
    assert set(views.VIEW_LABELS.values()) == set(views.VIEWS)
    assert set(views.WHY_LABELS.values()) == set(views.WHYS)
    p = valid()
    p["risks"][0]["view"] = invalid
    with pytest.raises(decision.LLMError):
        check(p)
