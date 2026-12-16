"""仅同次、同股、可核对日期的工具原始行能成为证据。"""

import pytest

from stock_monitor import ai_facts, ai_tool_facts

FINANCE = "【600156 财务摘要 · AKShare】（报告期降序，金额折亿，同比为累计口径）\n经营现金流（新→旧 20260930 / 20260630 / 20260331 / 20251231）：-0.8亿 / -0.6亿 / -0.7亿 / -0.5亿"
BOARD = "【600156 东财近10日龙虎榜 2026-12-02 至 2026-12-15】共 2 次上榜：2026-12-15 净买额+0.12亿（普通席位卖出，成功率35.42%）；2026-12-14 净买额-0.08亿（普通席位卖出，成功率15.96%）"


def snapshot():
    return {"stock": {"symbol": "600156", "evidence_day": "2026-12-15"}}


def event(text=FINANCE, **extra):
    return {
        "name": "get_fundamental_snapshot" if "财务" in text else "get_lhb_info",
        "ok": True,
        "result": text,
        "args": {},
        **extra,
    }


def test_tool_dates_units_and_minimal_trace():
    source = snapshot()
    actual = ai_facts.with_tools(source, [event(), event(BOARD)])
    assert "tool_flows" not in source["stock"]
    extracted = ai_tool_facts.extract(source["stock"], [event(), event(BOARD)])
    assert len(actual["flow_sources"]) == len(extracted) == 6
    assert actual["flow_sources"]["operating_20260930"]["value"] == -80000000
    assert actual["flow_sources"]["lhb_20261215"]["value"] == 12000000
    assert "普通席位" not in str(actual)
    assert {"kind": "operating", "day": "2026-09-30", "value": -80000000, "precision": 10000000} in extracted
    assert {"kind": "lhb", "day": "2026-12-15", "value": 12000000, "precision": 1000000} in extracted


@pytest.mark.parametrize(
    "bad",
    [
        event(ok=False),
        event(ok=1),
        event(name="get_news_detail"),
        event(args={"symbol": "600156"}),
        event(FINANCE.replace("600156", "600157")),
        event(FINANCE.replace("20260930", "20261231")),
        event(FINANCE.replace("20260930", "20260929")),
        event(FINANCE.replace("20260930", "20260630")),
        event(FINANCE.replace("20260930", "20230930")),
        event(FINANCE.replace("-0.8亿 / ", "")),
        event(BOARD.replace("600156", "600157")),
        event(BOARD.replace("至 2026-12-15", "至 2026-12-14")),
        event(BOARD.replace("12-14", "12-16")),
        event(BOARD.replace("12-14", "11-02")),
        event(BOARD.replace("+0.12亿", "+0.12万元")),
        event(BOARD.replace("共 2", "共 3")),
        event(BOARD.replace("2026-12-02", "2024-12-02")),
        event("新闻正文" + FINANCE),
        event("说明" + BOARD),
    ],
)
def test_unsafe_results_are_not_tool_evidence(bad):
    assert not ai_facts.with_tools(snapshot(), [bad])["flow_sources"]


def test_tool_conflicts_never_appear_in_catalog():
    raw = snapshot()
    raw["stock"]["extra_evidence"] = ["2026-09-30 累计经营现金净额 -5.855亿"]
    stock = ai_facts.with_tools(raw, [event(), event(BOARD), event(BOARD.replace("+0.12亿", "+0.22亿"))])
    assert "operating_20260930" not in stock["flow_sources"]
    assert "lhb_20261215" not in stock["flow_sources"]
    assert "lhb_20261214" in stock["flow_sources"]


def test_358_replay_flow_validation_and_patch_without_tool_text():
    from stock_monitor import ai_contract, analyzer, decision
    from tests.ai_reply import reply

    source = snapshot()
    trace = [event(), event(BOARD)]
    source["stock"] = ai_facts.with_tools(source, trace)
    data = {
        "summary": "2026Q3归母净利-0.4亿、经营现金流-0.8亿",
        "counterevidence": "12-15龙虎榜净买额为+0.12亿",
    }
    checked = analyzer.parse_decision(reply(**data)).model_dump()
    assert not decision.isolate_unverified_flows(checked, source["stock"])
    with pytest.raises(analyzer.LLMError) as err:
        ai_contract.checked(
            reply(confidence="65%", **data),
            source,
            {"price": 1290.88, "ma20": 1305.17},
            trace,
            "v1",
            analyzer.llm_config(),
            asof="2026-12-15",
            quote_time="2026-12-15 15:00:00",
            prompt_hash=analyzer.prompt_hash("v1"),
        )
    draft = err.value.draft
    assert draft and "普通席位" not in str(draft) and "AKShare" not in str(draft)
    assert ai_contract.revalidate(draft, {"confidence": 0.64}) == {"confidence": 0.64}


def test_trace_remains_original_while_next_round_can_use_fact_ids(monkeypatch):
    from stock_monitor import llmtools

    monkeypatch.setattr(llmtools, "execute_tool", lambda name, args, snapshot: FINANCE)
    rounds = []

    def post(messages, specs):
        rounds.append(len(messages))
        if not messages:
            return {
                "tool_calls": [
                    {"id": "call", "function": {"name": "get_fundamental_snapshot", "arguments": "{}"}}
                ]
            }
        assert "operating_20260930" in messages[-1]["content"]
        return {"content": "ok"}

    result, trace = llmtools.run_tool_loop(snapshot(), post, [])
    assert rounds == [0, 2] and result == "ok" and trace == [event()]


def test_verified_tool_refs_survive_formal_and_repair():
    from stock_monitor import ai_contract, analyzer
    from tests.ai_reply import reply

    source = snapshot()
    trace = [event(), event(BOARD)]
    source["stock"] = ai_facts.with_tools(source, trace)
    args = (source, {"price": 1290.88, "ma20": 1305.17}, trace, "v1", analyzer.llm_config())
    kwargs = {
        "asof": "2026-12-15",
        "quote_time": "2026-12-15 15:00:00",
        "prompt_hash": analyzer.prompt_hash("v1"),
    }
    data = {"summary": "[fact:operating_20260930]", "counterevidence": "[fact:lhb_20261215]"}
    result, _ = ai_contract.checked(reply(**data), *args, **kwargs)
    assert "-0.8亿" in result.summary and "+0.12亿" in result.counterevidence
    with pytest.raises(analyzer.LLMError) as err:
        ai_contract.checked(reply(confidence="65%", **data), *args, **kwargs)
    draft = err.value.draft
    assert draft and ai_contract.revalidate(draft, {"confidence": 0.64}) == {"confidence": 0.64}
    draft["context"]["flow_sources"].pop("lhb_20261215")
    with pytest.raises(analyzer.LLMError):
        ai_contract.revalidate(draft, {"confidence": 0.64})
