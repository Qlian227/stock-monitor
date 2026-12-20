"""Do not normalize a duplicate, an unknown evidence key or an extra counterargument field."""

import json

import pytest

from stock_monitor import analyzer, decision, research_evidence
from tests.test_research_plan import check, sample, valid


def _rank(data):
    for field in ("reasons", "risks"):
        data[field] = {f"p{i + 1}": point for i, point in enumerate(data[field])}


def fixture():
    snapshot = sample()
    _, catalog = research_evidence.build(
        snapshot, decision.anchors(snapshot["stock"], 45.25)
    )
    raw = valid()
    _rank(raw)
    raw["buy_plan"] = {
        k: raw.pop(k) for k in ("suggested_position", "holding_period", "entry")
    }
    raw["buy_plan"]["entry"]["volume_ratio_min"] = "none"
    return snapshot, catalog, raw


def test_provider_prevents_both_wire_shapes():
    from stock_monitor import ai_submission as submission

    snap, catalog, raw = fixture()
    schema = submission.function(catalog, snap)["function"]["parameters"]
    point = schema["$def"]["point"]
    assert (
        schema["properties"]["counterevidence"]
        == schema["properties"]["risks"]["anyOf"][0]["properties"]["p1"]
        == {"$ref": "#/$def/point"}
    )
    assert point["additionalProperties"] is False
    assert set(point["required"]) == {"view", "facts"}
    assert point["properties"]["facts"]["items"]["enum"] == sorted(catalog)
    decoded = submission.decode(raw, catalog, snap)
    assert check(decoded)[0].decision == "buy"


@pytest.mark.parametrize(
    "case",
    ["extra", "duplicate", "list", "foreign", "missing", "number", "empty", "too_many"],
)
def test_malformed_still_rejected(case):
    from stock_monitor import ai_submission as submission

    snap, catalog, raw = fixture()
    point = raw["risks"]["p1"]
    if case == "extra":
        raw["counterevidence"]["note"] = "invented"
    if case == "list":
        point["facts"] = [["market_net_neg"]]
    if case == "foreign":
        point["facts"] = ["foreign"]
    if case == "missing":
        point.pop("facts")
    if case == "number":
        point["facts"] = [1]
    if case == "empty":
        point["facts"] = []
    if case == "too_many":
        point["facts"] = list(catalog)[:4]
    if case == "duplicate":
        point["facts"] *= 2
    text = json.dumps(raw)

    with pytest.raises(decision.LLMError):
        from stock_monitor import ai_contract

        submission.decode(ai_contract._object(text, patch=True), catalog, snap)


def test_combinations_are_lossless():
    from itertools import combinations, permutations

    from stock_monitor import ai_submission

    snap, catalog, raw = fixture()
    for n in (1, 2, 3):
        for group in combinations(sorted(catalog), n):
            for wire in permutations(group):
                raw["counterevidence"]["facts"] = list(wire)
                assert ai_submission.decode(raw, catalog, snap)["counterevidence"][
                    "facts"
                ] == list(group)


def test_swapping_only_fact_ids_preserves_semantics():
    from stock_monitor import ai_submission

    snap, catalog, raw = fixture()
    a = ai_submission.decode(raw, catalog, snap)
    raw["reasons"]["p1"]["facts"].reverse()
    original = json.dumps(raw)
    b = ai_submission.decode(raw, catalog, snap)
    assert a == b
    assert check(a)[0] == check(b)[0]
    assert json.dumps(raw) == original


def _call(name, raw, idx="one"):
    return {
        "type": "function",
        "id": idx,
        "function": {
            "name": name,
            "arguments": raw if isinstance(raw, str) else json.dumps(raw),
        },
    }


def _live(monkeypatch):
    from stock_monitor import ai_quality
    from tests.ai_reply import plan_reply
    from tests.test_analyzer import fake_live_snapshot

    snapshot = fake_live_snapshot(monkeypatch)
    monkeypatch.setattr(ai_quality, "mode", lambda: "strict_tool")
    monkeypatch.setattr(
        analyzer,
        "llm_config",
        lambda: {
            "model": "deepseek-flash",
            "api_key": "offline-key",
            "base_url": "https://api.deepseek.com",
            "timeout": 7,
        },
    )
    data = json.loads(plan_reply())
    _rank(data)
    data["buy_plan"] = "none"
    return snapshot, data


def _reply(*calls, content=None, finish="tool_calls"):
    import httpx

    message = {"role": "assistant", "tool_calls": list(calls), "content": content}
    return httpx.Response(
        200, json={"choices": [{"finish_reason": finish, "message": message}]}
    )


def test_single_submit_is_not_a_query(monkeypatch):
    snapshot, raw = _live(monkeypatch)
    raw["reasons"]["p1"]["facts"].append("volume_ratio")
    requests = []

    def post(url, **kw):
        assert url == "https://api.deepseek.com/beta/chat/completions"
        payload = kw["json"]
        requests.append(payload)
        names = {t["function"]["name"] for t in payload["tools"]}
        if len(requests) == 1:
            assert "submit_research" not in names and "V24" not in str(payload)
            return _reply(content="研究要点示例，仅供定稿。", finish="stop")
        assert names == {"submit_research", "insufficient_evidence"}
        assert "response_format" not in payload and "最终只输出一个 JSON" not in str(
            payload
        )
        assert all(tool["function"]["strict"] for tool in payload["tools"])
        return _reply(_call("submit_research", raw))

    monkeypatch.setattr(analyzer.httpx, "post", post)
    record = analyzer.analyze_snapshot(snapshot)
    audit = record["snapshot"]["audit"]
    assert "研究要点示例" not in str(record)
    assert audit["diagnostics"]["submissions"] == 1
    assert len(requests) == 2 and not record["snapshot"].get("tool_calls")
    assert audit["quality"] == "verified" and audit["response_format"] == "strict_tool"
    assert (
        audit["prompt_hash"]
        == analyzer.prompt_hash("v1", strict_submission=True)
        != analyzer.prompt_hash("v1")
    )
    assert record["reasons"][0] in record["summary"] and "量比" in record["summary"]


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate",
        "extra",
        "obsolete_slots",
        "missing",
        "unknown",
        "stop",
        "decline",
        "mixed",
        "twice",
        "body",
        "bad_args",
        "early",
        "early_json",
        "duplicate_ids",
        "early_429",
        "missing_call",
        "plain",
        "truncated",
        "repeated_key",
        "bad_stop",
        "wrong_buy",
        "wrong_model",
        "400",
        "429",
    ],
)
def test_no_redelivery_or_promotion(monkeypatch, bad):
    import httpx

    snapshot, raw = _live(monkeypatch)
    risk = raw["risks"]["p1"]
    if bad == "duplicate":
        risk["facts"].append(risk["facts"][0])
    if bad == "extra":
        raw["counterevidence"]["arbitrary-private-extra-field"] = 1
    if bad == "obsolete_slots":
        risk["before"] = "price"
    if bad == "missing":
        risk.pop("facts")
    if bad == "unknown":
        risk["facts"] = ["nonexistent"]
    if bad == "bad_stop":
        raw["invalid_if"]["price"] = 1300
    if bad == "wrong_buy":
        raw["decision"] = "buy"
    if bad == "wrong_model":
        old = analyzer.llm_config()
        monkeypatch.setattr(
            analyzer,
            "llm_config",
            lambda: {**old, "base_url": "https://example.invalid"},
        )
    count = 0

    def post(*args, **kwargs):
        nonlocal count
        count += 1
        call = _call("submit_research", raw)
        if count == 1:
            if bad == "early":
                return _reply(call)
            if bad == "early_json":
                return _reply(content=json.dumps(raw), finish="stop")
            if bad == "early_429":
                return httpx.Response(429)
            if bad == "bad_args":
                return _reply(_call("get_fundamental_snapshot", {"extra": 1}))
            if bad == "duplicate_ids":
                return _reply(
                    _call("get_fundamental_snapshot", {}), _call("get_lhb_info", {})
                )
            return _reply(content="这里只是研究假设", finish="stop")
        if bad in ("400", "429"):
            return httpx.Response(int(bad), text="tools unsupported")
        if bad == "plain":
            return _reply(content=json.dumps(raw), finish="stop")
        if bad == "missing_call":
            return _reply(finish="stop")
        if bad == "decline":
            return _reply(_call("insufficient_evidence", {}))
        if bad == "mixed":
            return _reply(call, _call("get_fundamental_snapshot", {}, "two"))
        if bad == "twice":
            return _reply(call, _call("submit_research", raw, "two"))
        if bad == "body":
            return _reply(call, content="more text")
        if bad == "truncated":
            return _reply(call, finish="length")
        if bad == "stop":
            return _reply(call, finish="stop")
        if bad == "repeated_key":
            return _reply(
                _call("submit_research", '{"watch":"W2",' + json.dumps(raw)[1:])
            )
        return _reply(call)

    monkeypatch.setattr(analyzer.httpx, "post", post)
    with pytest.raises(decision.LLMError) as error:
        analyzer.analyze_snapshot(snapshot)
    early = bad in ("early", "early_json", "early_429", "duplicate_ids", "bad_args")
    assert error.value.draft is None and count == (
        0 if bad == "wrong_model" else 1 if early else 2
    )
    assert error.value.diagnostics.get("submissions", 0) == int(
        not early and bad != "wrong_model"
    )
    assert "arbitrary-private-extra-field" not in str(error.value.diagnostics)
    if bad in ("missing", "extra", "duplicate", "obsolete_slots"):
        detail = error.value.diagnostics["fact_details"][0]
        assert (
            detail["category"]
            == {
                "missing": "missing",
                "extra": "unexpected",
                "duplicate": "duplicate",
                "obsolete_slots": "unexpected",
            }[bad]
        )
        assert detail["slot"] in ("before", "point", "middle", "after")


def test_only_this_round_can_unlock_facts(monkeypatch):
    from stock_monitor import llmtools
    from tests.test_proof_tools import FINANCE

    snapshot, raw = _live(monkeypatch)
    key = "operating_20260630_neg"
    raw["risks"]["p1"]["facts"] = [key]
    rounds = []

    def post(url, **kwargs):
        tools = kwargs["json"]["tools"]
        rounds.append(tools)
        if len(rounds) == 1:
            assert key not in str(tools)
            return _reply(_call("get_fundamental_snapshot", {}))
        if len(rounds) == 2:
            assert key not in str(tools)
            return _reply(content="经营现金流承压", finish="stop")
        assert key in str(tools) and key in kwargs["json"]["messages"][-1]["content"]
        return _reply(_call("submit_research", raw))

    monkeypatch.setattr(analyzer.httpx, "post", post)
    monkeypatch.setattr(
        llmtools,
        "execute_tool",
        lambda *a: (
            FINANCE.replace("600156", "600519")
            .replace("20260930 / ", "")
            .replace("-0.8亿 / ", "")
        ),
    )
    record = analyzer.analyze_snapshot(snapshot)
    assert len(rounds) == 3 and len(record["snapshot"]["tool_calls"]) == 1
    audit = record["snapshot"]["audit"]
    assert any(c["id"] == key for c in audit["claims"])
    assert all("strict" not in s["function"] for s in llmtools.TOOL_SPECS)


def test_reordered_primary_cannot_be_counterargument():
    raw = valid()
    first = raw["reasons"][0]
    raw["counterevidence"] = {**first, "facts": first["facts"][::-1]}
    with pytest.raises(decision.LLMError, match="重复引用"):
        check(raw)


def test_protocol_setting_is_account_local(tmp_db):
    from stock_monitor import ai_quality

    ai_quality.set_mode("strict_tool")
    assert ai_quality.mode() == "strict_tool"
    assert (
        ai_quality.clean_diagnostics({"response_format": "strict_tool"})[
            "response_format"
        ]
        == "strict_tool"
    )


@pytest.mark.parametrize("field,low,high", [("reasons", 2, 5), ("risks", 1, 4)])
def test_exact_number_of_points(field, low, high):
    from stock_monitor import ai_submission

    snap, catalog, raw = fixture()
    shape = ai_submission.function(catalog, snap)["function"]["parameters"][
        "properties"
    ][field]["anyOf"]
    assert [len(obj["required"]) for obj in shape] == list(range(low, high + 1))
    first = raw[field]["p1"]
    for n in range(7):
        raw[field] = {f"p{i + 1}": first for i in range(n)}
        if low <= n <= high:
            assert len(ai_submission.decode(raw, catalog, snap)[field]) == n
        else:
            with pytest.raises(decision.LLMError):
                ai_submission.decode(raw, catalog, snap)
    raw[field] = {"p1": first, "p3": first}
    with pytest.raises(decision.LLMError):
        ai_submission.decode(raw, catalog, snap)


def test_final_context_is_independent_after_tool_budget(monkeypatch):
    snapshot, raw = _live(monkeypatch)
    from stock_monitor import ai_submission, llmtools

    def exhausted(data, lookup, messages, **kwargs):
        messages.extend(
            [
                {"role": "assistant", "content": "未完成的工具回合", "tool_calls": []},
                {"role": "tool", "content": "工具链中待废弃的原始指令"},
            ]
        )
        return "", [
            {
                "name": "get_kline_detail",
                "ok": False,
                "result": "失败信息不属于证据",
                "args": {},
            }
        ]

    monkeypatch.setattr(llmtools, "run_tool_loop", exhausted)
    seen = []

    def reply(url, **kw):
        messages = kw["json"]["messages"]
        seen.append(messages)
        return _reply(_call("submit_research", raw))

    monkeypatch.setattr(analyzer.httpx, "post", reply)
    analyzer.analyze_snapshot(snapshot)
    assert len(seen) == 1
    assert [part["role"] for part in seen[0]] == ["system", "user"]
    assert ai_submission.RESEARCH not in str(seen)
    assert "未完成的工具回合" not in str(seen) and "失败信息不属于证据" not in str(seen)
    assert "本次可选证据" in seen[0][-1]["content"]


@pytest.mark.parametrize(
    "kind,reason", [("multi", "提交次数超过一次"), ("mixed", "提交同时包含正文")]
)
def test_distinct_terminal_diagnostics_do_not_echo_output(kind, reason):
    from stock_monitor import ai_submission, jobs

    message = {"tool_calls": [_call("submit_research", {})]}
    if kind == "multi":
        message["tool_calls"].append(_call("submit_research", {}, "extra"))
    else:
        message["content"] = "do not keep this model text"
    with pytest.raises(decision.LLMError) as e:
        ai_submission.terminal(message)
    assert reason in jobs.classify_error(str(e.value))
    assert "model text" not in str(e.value)


@pytest.mark.parametrize("view", ["V7", "V18", "V9", "V21", "V5", "V16", "V19"])
@pytest.mark.parametrize("field", ["reasons", "risks", "counterevidence"])
def test_topic_needs_its_own_evidence(field, view):
    from stock_monitor import ai_submission

    snap, catalog, raw = fixture()
    if field == "counterevidence":
        point = raw[field]
    else:
        point = raw[field]["p1"]
    point.update(view=view, facts=["price_gt_ma20"])
    with pytest.raises(decision.LLMError, match="缺少与观点匹配的证据"):
        check(ai_submission.decode(raw, catalog, snap))


@pytest.mark.parametrize(
    "view,key",
    [
        ("V7", "industry_net_pos"),
        ("V18", "industry_net_pos"),
        ("V5", "volume_ratio"),
        ("V16", "volume_ratio"),
        ("V19", "market_net_neg"),
    ],
)
def test_topic_checks_only_its_own_references(view, key):
    from stock_monitor import ai_submission

    snap, catalog, raw = fixture()
    raw["reasons"]["p1"].update(view=view, facts=[key, "price_gt_ma20"])
    assert check(ai_submission.decode(raw, catalog, snap))[0].decision == "buy"
