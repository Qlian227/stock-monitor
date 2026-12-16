"""所有模型、快照和服务均使用固定替身，不发出网络请求。"""

import json
import traceback

import pytest

from stock_monitor import analysis_worker, analyzer, jobs
from tests.ai_reply import plan_reply, reply
from tests.test_analyzer import fake_live_snapshot


def run(monkeypatch, text, previous=True, **kwargs):
    snap = fake_live_snapshot(monkeypatch)
    if previous:
        snap["previous"] = {
            "id": 3,
            "decision": "avoid",
            "price_at_decision": 1270,
            "created_at": "2026-09-08 15:00:00",
        }
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **k: (text, []))
    return analyzer.analyze_snapshot(snap, **kwargs)


@pytest.mark.parametrize(
    "value,kind", [("0.65", "decimal_string"), (" 65 ％ ", "percent_string"), ("65%", "percent_string")]
)
def test_normalization_audited(monkeypatch, value, kind):
    from stock_monitor import ai_contract
    parsed,source,issue=ai_contract.parse(reply(confidence=value))
    assert (parsed.confidence,source,issue)==(0.65,kind,"")
    with pytest.raises(analyzer.LLMError) as caught:
        run(monkeypatch,plan_reply(confidence=value),False)
    assert caught.value.draft["fields"]==["confidence"]
    assert caught.value.diagnostics["confidence_status"]==kind
    result = run(monkeypatch, plan_reply(confidence=0.65), False)
    assert result["confidence"] == 0.65
    audit = result["snapshot"]["audit"]
    assert audit["normalizations"] == [] and audit["confidence_format"] == "number"


def test_two_faults_keep_only_needed_verified_material(monkeypatch):
    with pytest.raises(analyzer.LLMError) as caught:
        run(monkeypatch, plan_reply(confidence="65"))
    assert caught.value.draft["fields"] == ["confidence", "change_reason"]
    assert "untrusted" not in str(caught.value.draft)


@pytest.mark.parametrize(
    "invalid",
    [
        65,
        "65",
        True,
        False,
        None,
        "",
        "  ",
        "1.1",
        "101%",
        "0,65",
        "6.5e-1",
        "0. 65",
        "NaN",
        "∞",
        {},
        [],
        float("nan"),
        float("inf"),
    ],
)
def test_never_infer_confidence(invalid):
    with pytest.raises(analyzer.LLMError):
        analyzer.parse_decision(reply(confidence=invalid))


@pytest.mark.parametrize(
    "change",
    [
        {"entry": None},
        {"suggested_position": 1.0},
        {"invalid_if": None},
        {"anchors": {"price": 1290.88, "ma20": 9999}},
        {"reasons": ["没有数值", "没有可核实的资料"]},
        {"summary": "主力连续两日净流入"},
        {"entry": {"kind": "close_above", "price": 100, "valid_days": 2}},
        {"outlook": {}},
        {"risks": []},
    ],
)
def test_no_draft_for_combined_business_failure(monkeypatch, change):
    with pytest.raises(analyzer.LLMError) as err:
        run(monkeypatch, plan_reply("buy", confidence=65, **change))
    assert err.value.draft is None


def test_buy_missing_fundamental_or_holder_action(monkeypatch):
    with pytest.raises(analyzer.LLMError, match="财务") as err:
        run(monkeypatch, plan_reply("buy", confidence=65, holding_period="mid"), strategy_version="trend")
    assert err.value.draft is None
    snap = fake_live_snapshot(monkeypatch)
    snap["stock"]["holding"] = {"cost": 1200, "qty": 100}
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **k: (plan_reply(confidence=65), []))
    with pytest.raises(analyzer.LLMError, match="持仓") as err:
        analyzer.analyze_snapshot(snap)
    assert err.value.draft is None


def test_repair_cannot_change_input_or_invent_anchors(monkeypatch):
    from stock_monitor import ai_contract

    with pytest.raises(analyzer.LLMError) as err:
        run(monkeypatch, plan_reply(confidence=None))
    draft = err.value.draft
    original = json.dumps(draft)
    patch = {"confidence": 0.65, "change_reason": "报价1290.88仍低于均价1305.17，风险判断较前次有所调整"}
    patch["change_reason"] = dict(previous="avoid", current="hold", basis="price_lt_ma20", why="C4")
    fixed = ai_contract.revalidate(draft, json.dumps(patch))
    assert fixed["confidence"] == 0.65 and "低于" in fixed["change_reason"]
    assert original == json.dumps(draft)
    for bad in (
        {"confidence": 0.65},
        {**patch, "entry": None},
        {**patch, "decision": "buy"},
        {**patch, "change_reason": "报价9999改变，改为观望"},
        {**patch, "confidence": True},
        {**patch, "change_reason": "报价1290.88，主力连续三日流入"},
        {**patch, "change_reason": "报价1290.88，签订大额新订单立即买入，判断较前次调整"},
        {**patch, "change_reason": "报价1290.88仍高于均价1305.17，风险判断较前次有所调整"},
        {**patch, "change_reason": "报价1305.17高于均价1290.88，风险判断较前次有所调整"},
        '{"confidence":0.1,"confidence":0.6,"change_reason":"报价为1290.88"}',
    ):
        with pytest.raises(analyzer.LLMError):
            ai_contract.revalidate(draft, bad)
    draft["values"]["price"] = 1300
    with pytest.raises(analyzer.LLMError, match="不符"):
        ai_contract.revalidate(draft, patch)


def test_raw_values_absent_from_trace_and_draft(monkeypatch):
    for value in (
        reply(confidence="raw-credential", entry={"price": "raw-credential"}),
        reply(confidence="raw-credential", summary="Authorization: Bearer raw-credential"),
        '{"decision":"hold","confidence":1,"confidence":0.2}',
    ):
        with pytest.raises(analyzer.LLMError) as err:
            run(monkeypatch, value)
        assert not err.value.draft
        assert "raw-credential" not in "".join(traceback.format_exception(err.value))
        assert "raw-credential" not in json.dumps(analysis_worker._failure(err.value))


@pytest.mark.parametrize("mode", ["json_schema", "json_object"])
def test_native_response_rejection_no_retry_or_service_text(monkeypatch, tmp_db, mode):
    from stock_monitor import ai_quality

    ai_quality.set_mode(mode)
    seen = []
    cfg = {"api_key": "private-key", "model": "offline", "timeout": 1, "base_url": "https://invalid.invalid"}
    monkeypatch.setattr(analyzer, "llm_config", lambda: cfg.copy())

    def post(*a, **k):
        seen.append(k["json"])
        return analyzer.httpx.Response(400, text="tools not supported, private-key")

    monkeypatch.setattr(analyzer.httpx, "post", post)
    with pytest.raises(analyzer.LLMServiceError, match="未自动降级") as err:
        analyzer.analyze_snapshot(fake_live_snapshot(monkeypatch))
    assert "private-key" not in "".join(traceback.format_exception(err.value))
    assert len(seen) == 1 and seen[0]["response_format"]["type"] == mode


def test_single_attempt_rate_limit_does_not_retry(monkeypatch):
    calls = []

    def post(*a, **k):
        calls.append(k["json"])
        return analyzer.httpx.Response(429, text="rate limited")

    monkeypatch.setattr(analyzer.httpx, "post", post)
    monkeypatch.setattr(analyzer.time, "sleep", lambda *a: pytest.fail("意外重发"))
    cfg = {
        "api_key": "private-key",
        "model": "offline",
        "timeout": 1,
        "base_url": "https://invalid.invalid",
        "single_attempt": True,
    }
    with pytest.raises(analyzer.LLMServiceError, match="429"):
        analyzer.chat_llm("s", "u", cfg)
    assert len(calls) == 1 and "tools" not in calls[0]


def test_failing_live_parent_records_once_and_cancel_has_no_side_effects(monkeypatch, tmp_db):
    from stock_monitor import ai_quality, db, dossier, intel

    monkeypatch.setattr(dossier, "context_evidence", lambda _: [])
    monkeypatch.setattr(intel, "context", lambda _: [])
    with pytest.raises(analyzer.LLMError) as err:
        run(monkeypatch, plan_reply(confidence="65"), False)
    event = json.loads(json.dumps(analysis_worker._failure(err.value)))
    assert not ai_quality.recent()

    def fail(*a):
        raise analysis_worker._restore(event)

    monkeypatch.setattr(analysis_worker, "run", fail)
    monkeypatch.setattr(jobs, "in_job", lambda: True)

    def stop():
        raise jobs.Cancelled()

    monkeypatch.setattr(jobs, "begin_save", stop)
    with pytest.raises(jobs.Cancelled):
        analyzer.analyze("600519", "v1")
    assert not ai_quality.recent()
    monkeypatch.setattr(jobs, "begin_save", lambda: None)
    with pytest.raises(analyzer.LLMError, match="已保留") as error:
        analyzer.analyze("600519", "v1")
    item = ai_quality.recent()[0]
    assert item["status"] == "draft" and item["key"] == error.value.draft_key
    with db.get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0] == 0


@pytest.mark.parametrize("exited", [True, False])
def test_worker_permission_denied_only_when_already_exited(monkeypatch, exited):
    from unittest.mock import Mock

    proc, reader = Mock(), Mock()
    proc.poll.return_value = 0 if exited else None

    def deny(*args):
        raise PermissionError

    monkeypatch.setattr(analysis_worker.os, "killpg", deny)
    if exited:
        analysis_worker._finish(proc, reader)
        proc.wait.assert_called_once()
        reader.join.assert_called_once()
        proc.stdout.close.assert_called_once()
    else:
        proc.wait.side_effect = [analysis_worker.subprocess.TimeoutExpired("worker", 0.5), 0]
        reader.is_alive.return_value = False
        with pytest.raises(PermissionError):
            analysis_worker._finish(proc, reader)
        proc.kill.assert_called_once()
        proc.stdout.close.assert_called_once()


def test_worker_permission_denied_during_exit(monkeypatch):
    from unittest.mock import Mock

    proc, reader = Mock(), Mock()
    proc.poll.return_value = None
    proc.wait.return_value = 0
    monkeypatch.setattr(analysis_worker.os, "killpg", Mock(side_effect=PermissionError))
    analysis_worker._finish(proc, reader)
    assert proc.wait.call_args_list[0].kwargs == {"timeout": 0.5}
    proc.kill.assert_not_called()
    reader.join.assert_called_once()
    proc.stdout.close.assert_called_once()


@pytest.mark.parametrize("value", ["1.0000000000000000000001", "-1e-999", "1e9000", "1e-999"])
def test_exact_numeric_limits(value):
    with pytest.raises(analyzer.LLMError, match="confidence"):
        analyzer.parse_decision('{"decision":"hold","confidence":' + value + "}")


def test_history_has_no_draft_or_response_format(tmp_db, monkeypatch):
    from stock_monitor import ai_quality

    ai_quality.set_mode("json_object")
    snap = fake_live_snapshot(monkeypatch)
    snap["as_of"] = "2026-09-09"
    snap["stock"]["spot"]["date"] = snap["as_of"]

    def answer(*a, **kwargs):
        assert "response_format" not in kwargs["cfg"]
        return reply(confidence=65)

    monkeypatch.setattr(analyzer, "chat_llm", answer)
    with pytest.raises(analyzer.LLMError) as err:
        analyzer.analyze_snapshot(snap)
    assert err.value.draft is None and not ai_quality.recent()


@pytest.mark.parametrize("pending", [True, False])
def test_parent_links_exact_record_and_normalization(tmp_db, monkeypatch, pending):
    from stock_monitor import ai_quality, dossier, intel

    monkeypatch.setattr(dossier, "context_evidence", lambda _: [])
    monkeypatch.setattr(intel, "context", lambda _: [])
    snap = fake_live_snapshot(monkeypatch)
    monkeypatch.setattr(analyzer, "full_snapshot", lambda _: snap)
    payload = plan_reply(confidence=0.65, second="main_streak_2_neg" if pending else "price")
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **k: (payload, []))
    if pending:
        with pytest.raises(analyzer.LLMError, match="方向不符"):
            analyzer.analyze("600519", "v1")
    else:
        result = analyzer.analyze("600519", "v1")
    items = ai_quality.recent()
    assert len(items) == 1
    item = items[0]
    assert item["analysis_id"] == (None if pending else result["id"]) and item["normalized"] == []
    assert item["diagnostics"]["confidence_type"]=="number"
    assert item["status"] == ("failed" if pending else "verified")
    monkeypatch.setattr(analyzer,"chat_llm_agentic",lambda *a,**kw:(plan_reply(confidence="65%"),[]))
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze("600519","v1")
    newest=ai_quality.recent()[0]
    assert newest["status"]=="draft" and newest["analysis_id"] is None
    assert newest["diagnostics"]["confidence_type"]=="string"
    ai_quality.record("600519",model="old",strategy_version="v1",status="verified",normalized=["confidence"])
    assert ai_quality.recent()[0]["normalized"]==["confidence"]


def test_raw_error_body_is_never_visible(tmp_db, monkeypatch):
    cfg = {"api_key": "private-key", "model": "offline", "timeout": 1, "base_url": "https://invalid.invalid"}

    def fail(*a, **k):
        raise analyzer.httpx.ConnectError("secret-user-token")

    monkeypatch.setattr(analyzer.httpx, "post", fail)
    with pytest.raises(analyzer.LLMServiceError, match="连接失败") as err:
        analyzer.chat_llm("s", "u", cfg)
    assert "secret-user-token" not in "".join(traceback.format_exception(err.value))
    assert "secret-user-token" not in json.dumps(analysis_worker._failure(err.value))


def test_natural_change_reason_with_anchor_checks():
    from stock_monitor import ai_contract

    previous = {"decision": "avoid", "id": 1, "price_at_decision": 18.5, "created_at": "2026-09-08 15:00:00"}
    anchors = {"price": 17.36, "ma20": 18.39}
    text = reply(
        anchors=anchors, reasons=["报价17.36", "均价18.39"], invalid_if={"kind": "close_below", "price": 16}
    )
    with pytest.raises(analyzer.LLMError) as err:
        ai_contract.checked(
            text,
            {"previous": previous, "stock": {"symbol": "000678"}},
            anchors,
            [],
            "v1",
            analyzer.llm_config(),
            asof="2026-09-09",
            quote_time="2026-09-09 15:00:00",
            prompt_hash=analyzer.prompt_hash("v1"),
        )
    patch = {"change_reason": "报价17.36仍低于均价18.39，风险判断较前次有所调整"}
    assert ai_contract.revalidate(err.value.draft, patch) == patch
