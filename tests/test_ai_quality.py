"""不连接真实模型，复用正式模型合同和本地账户存储。"""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from stock_monitor import ai_contract, analyzer, db, jobs
from stock_monitor import ai_quality as quality
from stock_monitor.config import get_settings
from tests.ai_reply import reply


@pytest.fixture
def account(tmp_db):
    db.set_setting("llm_api_key", "local-test-credential")
    db.set_setting("llm_model", "offline")
    db.set_setting("llm_base_url", "https://example.invalid/v1")
    return tmp_db


def draft(previous=None):
    cfg = analyzer.llm_config()
    snap = {"stock": {"symbol": "000678"}, "previous": previous}
    with pytest.raises(analyzer.LLMError) as error:
        ai_contract.checked(reply(confidence="65"), snap, {"price": 1290.88, "ma20": 1305.17},
                            [], "v1", cfg, asof="2026-12-15", quote_time="2026-12-15 15:00:00",
                            prompt_hash=analyzer.prompt_hash("v1"))
    return error.value.draft


def insert(data=None):
    return quality.record("000678", model="offline", strategy_version="v1", status="draft",
                          reason="confidence 字符串数值越界", draft=data or draft())


def test_account_scope_and_mode(account, monkeypatch):
    quality.set_mode("json_schema")
    key = insert()
    with monkeypatch.context() as alt:
        alt.setenv("DB_PATH", str(account.with_name("other.db")))
        get_settings.cache_clear()
        db.init_db()
        assert quality.detail(key) is None
        assert not quality.recent() and quality.stats()["total"] == 0
        assert quality.mode() == "off"
        with pytest.raises(ValueError):
            quality.repair(key, confirmed=True)
        with pytest.raises(ValueError):
            quality.set_mode("auto")
        quality.set_mode("json_object")
    get_settings.cache_clear()
    assert quality.mode() == "json_schema" and quality.detail(key)["can_repair"]


def test_allowlisted_research_and_per_model_counts(account):
    data = draft()
    data["prompt"] = data["context"]["tool_input"] = data["decision"]["other"] = "discard-this"
    key = insert(data)
    row = quality.detail(key)
    assert row["research"]["anchors"] == ["报价（元） 1290.88", "20日均价（元） 1305.17"]
    assert row["research"]["missing"] == ["置信度"]
    assert not {"decision", "draft", "context"} & row.keys()
    with db.get_db() as conn:
        saved = conn.execute("SELECT draft FROM ai_quality").fetchone()[0]
        assert all(s not in saved for s in ("discard-this", "local-test-credential", "example.invalid"))
    for status in ("verified", "partial", "failed"):
        quality.record("000001", model="x", strategy_version="v1", status=status,
                       normalized=["confidence"] if status == "verified" else [],
                       reason="local-test-credential")
    counts = quality.stats()
    assert counts["total"] == 4 and len(counts["by_model"]) == 2
    assert counts["verified"] == counts["draft"] == counts["partial"] == counts["failed"] == 1
    assert quality.stats(model="x")["normalized"] == 1
    assert quality.stats(symbol="000678")["total"] == 1
    assert quality.recent("000678", 1)[0]["key"] == key
    assert quality.recent(limit=1, offset=3)[0]["key"] == key
    assert "local-test-credential" not in json.dumps(quality.recent())


def test_expiry_is_physical_and_stats_retained(account, monkeypatch):
    key = insert()
    row = quality.detail(key)
    monkeypatch.setattr(db, "now", lambda: row["expires_at"])
    assert not quality.detail(key)["research"]
    with db.get_db() as conn:
        assert tuple(conn.execute("SELECT draft,research FROM ai_quality").fetchone()) == (None, None)
    with pytest.raises(ValueError, match="过期"):
        quality.repair(key, confirmed=True)
    assert quality.stats()["draft"] == 1
    monkeypatch.setattr(db, "now", lambda: quality._shift(row["created_at"], days=90))
    db.init_db()
    assert quality.detail(key) is None


@pytest.mark.parametrize("confirmed", [False, 1, "true", None])
def test_explicit_confirmation_required(account, confirmed):
    key = insert()
    with pytest.raises(ValueError, match="确认"):
        quality.repair(key, confirmed=confirmed)
    assert quality.detail(key)["repair_calls"] == 0


def test_one_request_concurrent_and_no_signal(account, monkeypatch):
    key = insert()
    entered, resume = Event(), Event()
    calls = []

    def once(system, user, cfg, temperature):
        calls.append((cfg, user))
        entered.set()
        assert resume.wait(4)
        return '{"confidence": 0.61}'

    monkeypatch.setattr(analyzer, "chat_llm", once)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(quality.repair, key, confirmed=True)
        try:
            assert entered.wait(4)
            with pytest.raises(ValueError):
                quality.repair(key, confirmed=True)
            assert jobs.symbol_owner("000678")
        finally:
            resume.set()
        assert "已复核" in future.result()
    assert len(calls) == 1 and calls[0][0]["single_attempt"]
    assert "local-test-credential" not in calls[0][1]
    assert jobs.symbol_owner("000678") is None
    row = quality.detail(key)
    assert row["repair_status"] == "repaired" and row["repair_at"]
    assert row["patch"] == {"confidence": 0.61} and row["status"] == "draft"
    with db.get_db() as conn:
        assert conn.execute("SELECT count(*) FROM analyses").fetchone()[0] == 0
        assert conn.execute("SELECT draft FROM ai_quality").fetchone()[0] is None
    with pytest.raises(ValueError):
        quality.repair(key, confirmed=True)
    assert quality.stats()["repair_calls"] == quality.stats()["repaired"] == 1


@pytest.mark.parametrize("bad", ['{"confidence":true}', '{"confidence":0.6,"decision":"buy"}',
                                  '{"confidence":0.6,"confidence":0.62}', '{}', 'sk-secret-reply'])
def test_bad_patch_is_not_retried_or_saved(account, monkeypatch, bad):
    key = insert()
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **k: bad)
    with pytest.raises(ValueError, match="复核"):
        quality.repair(key, confirmed=True)
    row = quality.detail(key)
    assert not row["can_repair"] and not row["patch"] and "sk-secret-reply" not in str(row)
    assert quality.stats()["repair_failed"] == quality.stats()["repair_calls"] == 1
    monkeypatch.setattr(db, "now", lambda: row["expires_at"])
    assert not quality.detail(key)["research"]


@pytest.mark.parametrize("event", ["key", "model", "endpoint", "template", "holding", "new", "previous"])
def test_guard_changes_before_request(account, monkeypatch, event):
    key = insert()
    if event == "key":
        db.set_setting("llm_api_key", "")
    elif event == "model":
        db.set_setting("llm_model", "another")
    elif event == "endpoint":
        db.set_setting("llm_base_url", "https://another.invalid")
    elif event == "template":
        monkeypatch.setattr(analyzer, "prompt_hash", lambda v: "updated")
    elif event == "holding":
        with db.get_db() as conn:
            conn.execute("INSERT INTO watchlist(symbol,cost_price,quantity,added_at) VALUES('000678',10,100,?)",
                         (db.now(),))
    elif event == "previous":
        previous()
    else:
        insert()
    assert not quality.detail(key)["can_repair"]
    with pytest.raises(ValueError):
        quality.repair(key, confirmed=True)
    assert quality.detail(key)["repair_calls"] == 0


def previous():
    with db.get_db() as conn:
        conn.execute("""INSERT INTO analyses(symbol,decision,created_at,price_at_decision,strategy_version)
            VALUES('000678','avoid','2026-12-14 15:00:00',1200,'v1')""")
        return dict(conn.execute("SELECT id,decision,created_at,price_at_decision FROM analyses").fetchone())


def test_recheck_newer_record_after_call(account, monkeypatch):
    key = insert()

    def newer(*a, **kw):
        previous()
        return '{"confidence":0.7}'

    monkeypatch.setattr(analyzer, "chat_llm", newer)
    with pytest.raises(ValueError, match="已变更"):
        quality.repair(key, confirmed=True)
    assert not quality.detail(key)["patch"] and quality.detail(key)["repair_calls"] == 1


def test_no_retry_or_tools_under_rate_limit(account, monkeypatch):
    key = insert()
    quality.set_mode("json_schema")
    payloads = []

    def deny(*a, **kwargs):
        payloads.append(kwargs["json"])
        return analyzer.httpx.Response(429, text="local-test-credential")

    monkeypatch.setattr(analyzer.httpx, "post", deny)
    monkeypatch.setattr(analyzer.time, "sleep", lambda x: pytest.fail("不应重发"))
    with pytest.raises(ValueError, match="计费状态未知"):
        quality.repair(key, confirmed=True)
    assert len(payloads) == 1
    assert set(payloads[0]) == {"model", "messages", "temperature"}
    assert payloads[0]["model"] == "offline"
    assert "local-test-credential" not in str(quality.detail(key))


def test_cancel_and_symbol_lock(account, monkeypatch):
    key = insert()
    assert jobs.try_acquire_symbol("000678", "other")
    try:
        with pytest.raises(ValueError, match="已有任务"):
            quality.repair(key, confirmed=True)
    finally:
        jobs.release_symbol("000678", "other")
    assert quality.detail(key)["repair_calls"] == 0

    def cancel():
        raise jobs.Cancelled()

    with monkeypatch.context() as m:
        m.setattr(jobs, "check_cancel", cancel)
        with pytest.raises(jobs.Cancelled):
            quality.repair(key, confirmed=True)
    assert quality.detail(key)["repair_calls"] == 0

    def send(*a, **kw):
        monkeypatch.setattr(jobs, "check_cancel", cancel)
        return '{"confidence":0.7}'

    monkeypatch.setattr(analyzer, "chat_llm", send)
    with pytest.raises(jobs.Cancelled):
        quality.repair(key, confirmed=True)
    assert not quality.detail(key)["patch"] and jobs.symbol_owner("000678") is None
    assert quality.stats()["repair_cancelled"] == quality.stats()["repair_calls"] == 1


def test_interrupted_request_stays_spent(account, monkeypatch):
    key = insert()
    quality._reserve(key)
    stamp = quality.detail(key)["repair_at"]
    monkeypatch.setattr(db, "now", lambda: quality._shift(stamp, hours=1))
    db.init_db()
    assert quality.detail(key)["repair_status"] == "failed"
    with pytest.raises(ValueError):
        quality.repair(key, confirmed=True)
    assert quality.stats()["repair_calls"] == 1


def test_expiry_during_request(account, monkeypatch):
    key = insert()
    expires = quality.detail(key)["expires_at"]

    def slow(*a, **kw):
        monkeypatch.setattr(db, "now", lambda: expires)
        return '{"confidence":0.7}'

    monkeypatch.setattr(analyzer, "chat_llm", slow)
    with pytest.raises(ValueError, match="过期"):
        quality.repair(key, confirmed=True)
    assert not quality.detail(key)["patch"]
    assert not quality.detail(key)["research"]


def test_repaired_research_retained_without_temporary_material(account, monkeypatch):
    key = insert()
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: '{"confidence":0.7}')
    quality.repair(key, confirmed=True)
    stamp = quality.detail(key)["expires_at"]
    monkeypatch.setattr(db, "now", lambda: stamp)
    item = quality.detail(key)
    assert item["patch"] == {"confidence": .7} and item["research"]["price"] == 1290.88
    with db.get_db() as conn:
        assert conn.execute("SELECT draft FROM ai_quality").fetchone()[0] is None
    monkeypatch.setattr(db, "now", lambda: quality._shift(stamp, days=89))
    assert quality.detail(key) is None


@pytest.mark.parametrize("bad", [
    {"confidence": 0.7},
    {"confidence": 0.7, "change_reason": "报价1290.88说明已签大单，立即满仓买入"},
    {"confidence": 0.7, "change_reason": "报价9999突破均线，风险判断较前次有所调整"},
])
def test_two_gaps_partial_and_invented_patch_rejected(account, monkeypatch, bad):
    key = insert(draft(previous()))
    assert set(quality.detail(key)["fields"]) == {"confidence", "change_reason"}
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: json.dumps(bad))
    with pytest.raises(ValueError, match="复核"):
        quality.repair(key, confirmed=True)
    assert not quality.detail(key)["patch"]
    with db.get_db() as conn:
        assert conn.execute("SELECT count(*) FROM analyses").fetchone()[0] == 1


def test_cancelled_research_purged(account, monkeypatch):
    key = insert()

    def cancel(*a, **kw):
        raise jobs.Cancelled()

    monkeypatch.setattr(analyzer, "chat_llm", cancel)
    with pytest.raises(jobs.Cancelled):
        quality.repair(key, confirmed=True)
    row = quality.detail(key)
    assert row["repair_status"] == "cancelled" and row["research"]
    monkeypatch.setattr(db, "now", lambda: row["expires_at"])
    assert not quality.detail(key)["research"]


def test_double_gap_exact_patch_no_formal_update(account, monkeypatch):
    before = previous()
    key = insert(draft(before))
    patch = {"confidence": 0.67, "change_reason": "报价1290.88仍低于均价1305.17，风险判断较前次有所调整"}

    def fake(system, user, cfg, temperature):
        inp = json.loads(user)
        assert inp["previous"] == before and set(inp["fields"]) == set(patch)
        assert not {"context", "holding", "model", "endpoint_hash", "prompt_hash"} & inp.keys()
        return json.dumps(patch, ensure_ascii=False)

    monkeypatch.setattr(analyzer, "chat_llm", fake)
    quality.repair(key, confirmed=True)
    assert quality.detail(key)["patch"] == patch
    with db.get_db() as conn:
        saved = conn.execute("SELECT id,decision,created_at,price_at_decision FROM analyses").fetchall()
        assert [dict(r) for r in saved] == [before]


def test_original_material_unchanged_if_key_echoed(account):
    data = draft()
    data["decision"]["summary"] = "local-test-credential"
    with pytest.raises(ValueError, match="无法安全留存"):
        insert(data)
    assert quality.stats()["total"] == 0


def test_rate_denominators_and_independent_double_gap(account, monkeypatch):
    empty = quality.stats()
    assert empty["format_errors"] == empty["evidence_errors"] == 0
    assert empty["success_rate"] is empty["format_error_rate"] is empty["evidence_error_rate"] is None
    key = insert(draft(previous()))
    patch = {"confidence": .61, "change_reason": "报价1290.88仍低于均价1305.17，风险判断较前次有所调整"}
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: json.dumps(patch))
    quality.repair(key, confirmed=True)
    quality.record("000001", model="offline", strategy_version="v1", status="verified",
                   normalized=["confidence"])
    quality.record("000001", model="other", strategy_version="v1", status="partial")
    counts = quality.stats()
    assert counts["total"] == 3 and counts["repaired"] == 1
    assert counts["success_rate"] == counts["format_error_rate"] == 1 / 3
    assert counts["evidence_error_rate"] == 2 / 3
    a, b = counts["by_model"]
    assert a["model"] == "offline" and a["normalized"] == 1
    assert a["format_errors"] == a["evidence_errors"] == 1
    assert a["success_rate"] == a["format_error_rate"] == a["evidence_error_rate"] == .5
    assert b["evidence_error_rate"] == 1 and b["format_error_rate"] == b["success_rate"] == 0
    assert quality.stats(symbol="000678")["format_error_rate"] == 1


@pytest.mark.parametrize("reason,fmt,evidence", [
    ("证据校验失败，模型 JSON 结构不合规 confidence", 1, 0),
    ("证据校验失败，回复中未找到 JSON", 1, 0),
    ("证据校验失败，未说明结论变化的依据", 0, 1),
    ("证据校验失败，引用的数值与行情不符或少于两项", 0, 1),
    ("证据校验失败，买入触发价、失效价或持仓动作矛盾", 0, 1),
    ("证据不足，趋势买入缺少可核验财务资料", 0, 1),
    ("证据不足，仅有报价，已跳过模型调用", 0, 0),
    ("接口返回 422，结构化输出请求被拒", 0, 0),
    ("模型服务响应结构异常", 0, 0),
    ("行情或分析服务连接失败，请检查数据源与网络", 0, 0),
])
def test_failure_attribution(account, reason, fmt, evidence):
    quality.record("000678", model="offline", strategy_version="v1", status="failed", reason=reason)
    stats = quality.stats()
    assert stats["format_errors"] == fmt and stats["evidence_errors"] == evidence
    assert stats["success_rate"] == 0
