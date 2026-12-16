"""实时模型合同、判断变化和安全诊断。仅使用离线替身。"""

import json

import pytest

from stock_monitor import analyzer
from tests.ai_reply import plan_reply, replay_text, reply
from tests.test_analyzer import fake_live_snapshot


def run(monkeypatch, text, previous="hold"):
    snap = fake_live_snapshot(monkeypatch)
    if previous:
        snap["previous"] = {
            "decision": previous,
            "price_at_decision": 1310,
            "id": 1,
            "created_at": "2026-09-08 15:00:00",
        }
    return replay_text(monkeypatch, snap, text)


@pytest.mark.parametrize(
    "reason",
    [
        "无",
        "结论没有变化",
        "本次仍维持观望",
        "由回避改为观望，报价1290.88低于均价1305.17",
        "由观望改为回避，报价9999低于均价1305.17",
        "报价1290.88高于均价1305.17，风险判断较前次有所调整",
    ],
)
def test_reject_empty_false_or_reversed_changes(monkeypatch, reason):
    with pytest.raises(analyzer.LLMError) as error:
        run(monkeypatch, reply("avoid", change_reason=reason))
    assert error.value.draft["fields"] == ["change_reason"]


@pytest.mark.parametrize("value", ["0.65", "65%", " 65％ "])
def test_live_requires_native_number(monkeypatch, value):
    with pytest.raises(analyzer.LLMError) as error:
        run(monkeypatch, reply(confidence=value))
    assert error.value.draft["fields"] == ["confidence"]


@pytest.mark.parametrize(
    "reason",
    [
        "报价1290.88低于20日均线1305.17，风险上升，判断由观望调整为回避。",
        "报价从上次1310降至1290.88，风险判断由观望转为回避。",
        "较上次报价1310，现价1290.88，价格回落，由观望转为回避。",
        "本次报价1290.88元，低于MA20的1305.17元，由观望改为回避。",
        "本次报价1290.88仍低于均价1305.17，风险判断较前次有所调整。",
        "上次观望，本次回避。现价1290.88低于 MA20 1305.17，风险增加。",
    ],
)
def test_evidenced_changes_pass(monkeypatch, reason):
    result = run(monkeypatch, reply("avoid", change_reason=reason))
    diag = result["snapshot"]["audit"]["diagnostics"]
    assert diag["changed"] and diag["change_status"] == "valid"
    assert diag["previous_decision"] == "hold" and diag["current_decision"] == "avoid"


@pytest.mark.parametrize(
    "text",
    [
        "现价1290.88高于20日均线1305.17",
        "MA20低于报价1290.88",
        "现价1290.88 > MA20",
        "报价1290.88处于MA20上方",
        "报价1305.17，均线仍待检验",
        "20日均线为1290.88",
        "报价1290.88高于MA20（1305.17）",
    ],
)
@pytest.mark.parametrize("field", ["summary", "counterevidence", "reasons"])
def test_clear_price_conflicts_block_normal_decision(monkeypatch, text, field):
    value = text if field != "reasons" else ["报价1290.88", "MA20为1305.17", text]
    with pytest.raises(analyzer.LLMError, match="行情") as exc:
        run(monkeypatch, reply(**{field: value}))
    assert not exc.value.draft
    assert exc.value.diagnostics["stage"] == "validate"


@pytest.mark.parametrize(
    "text",
    [
        "现价1290.9低于20日均线1305.2",
        "若现价高于20日均线，需重新评估",
        "上次报价1310，高于20日均线1305.17",
        "昨日现价高于MA20，但今日承压",
        "现价1290.88仍低于MA20，反弹有压力",
    ],
)
def test_price_checks_skip_hypothetical_prior_and_rounding(monkeypatch, text):
    assert run(monkeypatch, reply(summary=text))["decision"] == "hold"


def mock_provider(monkeypatch, responses):
    calls = []
    cfg = {
        "model": "offline",
        "base_url": "https://provider.invalid",
        "api_key": "local-fake-credential",
        "timeout": 2,
    }
    monkeypatch.setattr(analyzer, "llm_config", lambda: cfg.copy())

    def post(*a, **kw):
        i = len(calls)
        calls.append(kw["json"])
        return analyzer.httpx.Response(200, json=responses[i])

    monkeypatch.setattr(analyzer.httpx, "post", post)
    return calls


def response(text, reason, **extra):
    return {
        "choices": [{"finish_reason": reason, "message": {"content": text, **extra}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 22, "total_tokens": 122, "secret": "leaked"},
    }


@pytest.mark.parametrize("finish", ["length", "content_filter", None, "unknown-sensitive", "tool_calls"])
def test_bad_finish_rejected_even_if_json_is_complete(monkeypatch, finish):
    calls = mock_provider(monkeypatch, [response(plan_reply(), finish)])
    with pytest.raises(analyzer.LLMServiceError) as err:
        analyzer.analyze_snapshot(fake_live_snapshot(monkeypatch))
    assert len(calls) == 1 and not err.value.draft
    diag = err.value.diagnostics
    assert diag["stage"] == "request" and diag["calls"] == 1
    assert diag["total_tokens"] == 122 and len(diag["prompt_hash"]) == 16
    assert "leaked" not in str(diag) and "sensitive" not in str(diag)
    assert diag["finish_reason"] in {"length", "content_filter", "missing", "other", "tool_calls"}


def test_two_round_response_totals_and_no_raw_tool_args(monkeypatch):
    tool = {
        "id": "a",
        "type": "function",
        "function": {"name": "not_a_tool", "arguments": '{"secret":"private"}'},
    }
    calls = mock_provider(
        monkeypatch, [response(None, "tool_calls", tool_calls=[tool]), response(plan_reply(), "stop")]
    )
    result = analyzer.analyze_snapshot(fake_live_snapshot(monkeypatch))
    diag = result["snapshot"]["audit"]["diagnostics"]
    assert len(calls) == diag["calls"] == 2 and diag["finish_reason"] == "stop"
    assert diag["tool_calls"] == diag["tool_errors"] == 1
    assert diag["prompt_tokens"] == 200 and diag["total_tokens"] == 244
    assert "confidence" in calls[-1]["messages"][-1]["content"]
    assert diag["confidence_type"] == "number" and diag["confidence_value"] == 0.6
    assert diag["elapsed_ms"] >= 0 and "private" not in str(diag) and "leaked" not in str(diag)


def test_failures_keep_safe_diagnostics_through_worker(monkeypatch):
    from stock_monitor import ai_contract, analysis_worker

    with pytest.raises(analyzer.LLMError) as err:
        run(monkeypatch, reply("avoid", confidence="65%", change_reason="无"))
    failure = analysis_worker._failure(err.value)
    decoded = analysis_worker._restore(json.loads(json.dumps(failure)))
    diag = decoded.diagnostics
    assert diag["stage"] == "validate" and diag["confidence_type"] == "string"
    assert diag["confidence_status"] == "percent_string" and "confidence_value" not in diag
    assert diag["change_status"] == "vague"
    assert decoded.draft["fields"] == ["confidence", "change_reason"]
    assert "无" not in decoded.draft["decision"]
    patch = {"confidence": "65%", "change_reason": "现价1290.88低于均价1305.17，风险判断较前次调整"}
    with pytest.raises(analyzer.LLMError):
        ai_contract.revalidate(decoded.draft, patch)
    patch["confidence"] = 0.65
    assert ai_contract.revalidate(decoded.draft, patch) == patch
    for bad in (
        "无",
        "不变",
        "出于风险考虑",
        "由回避改为观望，报价1290.88低于均价1305.17",
        "报价从上次1400降至1290.88，风险判断较前次调整",
    ):
        with pytest.raises(analyzer.LLMError):
            ai_contract.revalidate(decoded.draft, {**patch, "change_reason": bad})


def test_previous_only_rechecked_values_in_prompt(tmp_db, monkeypatch):
    from stock_monitor.db import get_db

    snap = fake_live_snapshot(monkeypatch)
    historical = {
        "stock": {"symbol": "600519", "indicators": {"ma20": 1340, "ma5": 1345}},
        "audit": {
            "quality": "verified",
            "anchors": {"price": 1310, "ma20": 1340, "ma5": 8888, "unknown": 1111},
            "summary": "private-previous-text",
        },
    }
    with get_db() as db:
        db.execute(
            "INSERT INTO analyses(symbol,decision,strategy_version,created_at,source,price_at_decision,snapshot) VALUES ('600519','hold','v1','2026-09-08 15:00:00','live',1310,?)",
            (json.dumps(historical),),
        )
    monkeypatch.setattr(analyzer, "full_snapshot", lambda _: snap)
    calls = mock_provider(monkeypatch, [response(plan_reply(), "stop")])
    result = analyzer._prepare_analysis("600519", "v1", [])
    prev = result["snapshot"]["audit"]["previous"]
    assert prev["anchors"] == {"price": 1310, "ma20": 1340}
    prompt = calls[0]["messages"][1]["content"]
    assert "1340" in prompt and "private-previous-text" not in prompt and "8888" not in prompt
    assert "上次同策略" in prompt and "change_reason" in prompt


def test_prompt_fingerprint_covers_final_check(monkeypatch):
    from stock_monitor import decision

    before = analyzer.prompt_hash("v1")
    monkeypatch.setattr(decision, "FINAL_CHECK", "另一版规则")
    assert analyzer.prompt_hash("v1") != before


@pytest.mark.parametrize("reason", ["判断由回避转为观望", "本次改为买入", "从观望调整为回避", "avoid→hold"])
def test_unchanged_cannot_claim_transition(monkeypatch, reason):
    with pytest.raises(analyzer.LLMError) as err:
        run(monkeypatch, reply("avoid", change_reason=reason), "avoid")
    assert err.value.diagnostics["change_status"] == "contradiction"
    assert not err.value.draft


def test_unchanged_flows_keep_partial_semantics(monkeypatch):
    result = run(monkeypatch, reply("avoid", change_reason="主力连续三日净流入"), "avoid")
    assert result["decision"] == "pending"
    audit = result["snapshot"]["audit"]
    assert audit["flow_details"] and audit["flow_details"] == audit["diagnostics"]["flow_details"]
    assert "主力连续三日净流入" not in str(audit["diagnostics"])
