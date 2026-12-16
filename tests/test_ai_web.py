"""AI 分析质量、任务反馈与修复交互。隔离账户和离线模型替身。"""

import re
import time
from threading import Event

import pytest
from fastapi.testclient import TestClient

from stock_monitor import ai_contract, ai_quality, analyzer, db, jobs
from stock_monitor.config import get_settings
from stock_monitor.decision import LLMError
from stock_monitor.main import app
from tests.ai_reply import plan_reply, reply

URL = "/ai/quality"


def test_empty_history_and_entrypoints(tmp_db):
    c = TestClient(app)
    page = c.get(URL + "?q=000678")
    assert page.status_code == 200
    assert "暂无质量记录" in page.text and "未保留原始结果" in page.text
    assert "private" in page.headers["cache-control"]
    assert URL + "?q=000678" in c.get("/stock/000678").text
    assert URL in c.get("/analyses").text
    assert URL + "/mode" in c.get("/settings").text


def _finish(job_id):
    for _ in range(200):
        row = jobs.get(job_id)
        if row and row["status"] in ("done", "error", "cancelled"):
            return row
        time.sleep(0.01)
    raise AssertionError("后台任务未结束")


def test_job_links_and_redaction(tmp_db, monkeypatch):
    key = "a" * 32

    def reject(symbol):
        err = LLMError("模型 JSON 结构不合规 confidence · 已保留待修复草稿")
        err.draft_key = key
        raise err

    monkeypatch.setattr(analyzer, "analyze", reject)
    c = TestClient(app)
    r = c.post("/analyze/000678?view=stock", follow_redirects=False)
    task_id = r.headers["location"].split("=")[-1]
    assert _finish(task_id)["status"] == "error"
    task = next(r for r in c.get("/jobs/status").json()["recent_done"] if r["id"] == task_id)
    assert task["draft_key"] == key and "置信度" in task["error_kind"]
    assert "变化" in jobs.classify_error("证据校验失败，未说明结论变化的依据")
    assert "hide-me" not in jobs.classify_error("证据校验失败，未说明结论变化的依据 hide-me")


@pytest.fixture
def draft_page(tmp_db):
    db.set_setting("llm_api_key", "offline-private-credential")
    db.set_setting("llm_model", "local-test")
    db.set_setting("llm_base_url", "https://example.invalid/v1")
    with pytest.raises(LLMError) as problem:
        ai_contract.checked(
            reply(confidence="65"),
            {"stock": {"symbol": "000678"}},
            {"price": 1290.88, "ma20": 1305.17},
            [],
            "v1",
            analyzer.llm_config(),
            asof="2026-12-15",
            quote_time="2026-12-15 15:00:00",
            prompt_hash=analyzer.prompt_hash("v1"),
        )
    key = ai_quality.record(
        "000678",
        model="local-test",
        strategy_version="v1",
        status="draft",
        reason=str(problem.value),
        draft=problem.value.draft,
    )
    return TestClient(app), key, URL + "/" + key


def _consent(c, path):
    page = c.get(path)
    assert page.status_code == 200 and "可能产生费用" in page.text and "return confirm(" in page.text
    token = re.search('name="token" value="([A-Za-z0-9_-]+)"', page.text)
    return {"token": token[1], "consent": "once"}


def test_repair_requires_explicit_consent_and_valid_account(draft_page, monkeypatch, tmp_db):
    c, key, path = draft_page
    calls = []
    monkeypatch.setattr(jobs, "submit", lambda *a, **kw: calls.append(kw))
    html = c.get(path).text
    assert "1305.17" in html and "模型置信度" in html and "000678" in html
    assert all(
        raw not in html for raw in ("offline-private-credential", "example.invalid", "跟踪均线", '"decision"')
    )
    assert path in c.get("/stock/000678").text
    assert path in c.get(URL).text
    assert c.get(path + "/repair").status_code == 405
    assert "授权无效" in c.post(path + "/repair", data={"consent": "once"}).text
    auth = _consent(c, path)
    assert "授权无效" in c.post(path + "/repair", data={"token": auth["token"]}).text
    assert "授权无效" in c.post(path + "/repair", data=auth).text
    assert (
        c.post(
            path + "/repair", headers={"Origin": "https://external.invalid"}, data=_consent(c, path)
        ).status_code
        == 403
    )
    auth = _consent(c, path)
    db.set_setting("llm_api_key", "different-test-credential")
    assert "授权无效" in c.post(path + "/repair", data=auth).text
    assert jobs.try_acquire_symbol("000678", "其他任务")
    try:
        assert "已有分析或修复任务" in c.post(path + "/repair", data=_consent(c, path)).text
    finally:
        jobs.release_symbol("000678", "其他任务")
    auth = _consent(c, path)
    with monkeypatch.context() as other:
        other.setenv("DB_PATH", str(tmp_db.with_name("second.db")))
        get_settings.cache_clear()
        db.init_db()
        assert c.get(path).status_code == 404
        assert path not in c.get(URL).text
        assert c.post(path + "/repair", data=auth).status_code == 404
    get_settings.cache_clear()
    with monkeypatch.context() as shared:
        shared.setenv("SHARED_MODE", "true")
        get_settings.cache_clear()
        assert 'name="token"' not in c.get(path).text
    get_settings.cache_clear()
    assert not calls and ai_quality.detail(key)["repair_calls"] == 0


@pytest.mark.parametrize("cancel", [True, False])
def test_confirm_once_poll_duplicate_cancel_and_repair(draft_page, monkeypatch, cancel):
    c, key, path = draft_page
    submitted, resume = Event(), Event()
    calls = []

    def offline(system, user, cfg, temperature):
        calls.append(cfg["single_attempt"])
        submitted.set()
        assert resume.wait(4)
        return '{"confidence":0.61}'

    monkeypatch.setattr(analyzer, "chat_llm", offline)
    auth = _consent(c, path)
    second_tab = _consent(c, path)
    ticket = c.post(path + "/repair", data=auth, follow_redirects=False)
    assert ticket.status_code == 303
    task_id = ticket.headers["location"].split("?job=")[1]
    try:
        assert submitted.wait(3)
        run = next(j for j in c.get("/jobs/status").json()["running"] if j["id"] == task_id)
        assert run["cancellable"] and "计费" in run["stage"]
        assert "data-repair-job" in c.get(path).text
        assert "授权无效" in c.post(path + "/repair", data=auth).text
        assert "请求修复一次" not in c.post(path + "/repair", data=second_tab).text
        if cancel:
            assert c.post("/jobs/" + task_id + "/cancel").is_success
    finally:
        resume.set()
    assert _finish(task_id)["status"] == ("cancelled" if cancel else "done")
    assert calls == [True] and not jobs.symbol_owner("000678")
    record = ai_quality.detail(key)
    assert record["repair_calls"] == 1 and record["repair_status"] == ("cancelled" if cancel else "repaired")
    html = c.get(ticket.headers["location"]).text
    assert ("61.00%" in html) is not cancel
    assert ("已取消" if cancel else "只读") in html and "请求修复一次" not in html
    with db.get_db() as conn:
        assert not conn.execute("SELECT 1 FROM analyses").fetchone()


def test_settings_stats_and_safe_unknowns(tmp_db, monkeypatch):
    c = TestClient(app)
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: pytest.fail("设置和查看不应触发模型"))
    for mode in ("off", "json_object", "json_schema"):
        page = c.post(URL + "/mode", data={"mode": mode})
        assert page.status_code == 200 and "输出方式已保存" in page.text
        assert ai_quality.mode() == mode and f'value="{mode}" selected' in page.text
    assert c.post(URL + "/mode", data={"mode": "unknown"}).status_code == 422
    assert (
        c.post(URL + "/mode", data={"mode": "off"}, headers={"Sec-Fetch-Site": "cross-site"}).status_code
        == 403
    )
    assert c.get(URL + "?days=91").status_code == 422
    assert c.get(URL + "?q=notacode").status_code == 422
    for i in range(25):
        ai_quality.record(
            "000678",
            model="model-one",
            strategy_version="v1",
            status="verified",
            normalized=["confidence"],
            analysis_id=i + 1,
        )
    key = ai_quality.record(
        "600505", model="model-two", strategy_version="v1", status="failed", reason="Bearer sensitive-text"
    )
    html = c.get(URL).text
    assert key in html and "下一页" in html and "按模型比较" in html and "sensitive-text" not in html
    assert "上一页" in c.get(URL + "?page=2").text
    assert key not in c.get(URL + "?q=000678").text
    selected = c.get(URL + "?model=model-one").text
    assert "已规范化" in selected and key not in selected and "/analysis/25" in selected
    assert "请求修复一次" not in c.get(URL + "/" + key).text
    assert "暂无质量记录" in c.get(URL + "?model=absent").text


def test_fresh_and_expired_authorization(draft_page, monkeypatch):
    from stock_monitor.web import ai_routes

    c, key, path = draft_page
    auth = _consent(c, path)
    monkeypatch.setattr(jobs, "submit", lambda *a, **kw: pytest.fail("过期或失效的授权禁止入队"))
    with ai_routes._LOCK:
        _, binding = ai_routes._tickets[auth["token"]]
        ai_routes._tickets[auth["token"]] = (0, binding)
    assert "授权无效" in c.post(path + "/repair", data=auth).text
    auth = _consent(c, path)
    ai_quality.record("000678", model="local-test", strategy_version="v1", status="verified")
    page = c.post(path + "/repair", data=auth)
    assert "已有更新的分析记录" in page.text and "请求修复一次" not in page.text
    stamp = ai_quality.detail(key)["expires_at"]
    monkeypatch.setattr(db, "now", lambda: stamp)
    expired = c.get(path).text
    assert "已过期" in expired and "1305.17" not in expired


def test_normalized_formal_analysis_and_worker_failure(tmp_db, monkeypatch):
    from stock_monitor import analysis_worker, dossier
    from tests.test_analyzer import fake_live_snapshot

    c = TestClient(app)
    db.set_setting("llm_model", "local-test")
    db.set_setting("llm_api_key", "offline-private-credential")
    monkeypatch.setattr(dossier, "context_evidence", lambda sym: [])
    monkeypatch.setattr(analyzer, "full_snapshot", lambda sym: fake_live_snapshot(monkeypatch))
    ai_quality.set_mode("json_object")
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **kw: (plan_reply(confidence="65%"), []))
    with pytest.raises(LLMError) as exc:
        analyzer.analyze("600519", strategy_version="v1")
    assert ai_quality.detail(exc.value.draft_key)["status"] == "draft"
    assert ai_quality.stats()["normalized"] == 0
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **kw: (plan_reply(confidence=0.65), []))
    record = analyzer.analyze("600519", strategy_version="v1")
    detail = c.get("/analysis/" + str(record["id"]))
    assert "百分数字符串" not in detail.text and "65%" in detail.text and "JSON 对象" in detail.text
    # 模拟升级前留存的格式记录，旧分析仍能查看原来的转换说明。
    snap = record["snapshot"]
    snap["audit"].update(normalizations=["confidence"], confidence_format="percent_string")
    with db.get_db() as conn:
        conn.execute("UPDATE analyses SET snapshot=? WHERE id=?", (db.dumps(snap), record["id"]))
        conn.execute("UPDATE ai_quality SET normalized=? WHERE analysis_id=?", (db.dumps(["confidence"]),record["id"]))
    detail = c.get("/analysis/" + str(record["id"]))
    assert "百分数字符串" in detail.text and "65%" in detail.text and "JSON 对象" in detail.text

    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **kw: (plan_reply(confidence="65"), []))
    monkeypatch.setattr(
        analysis_worker,
        "run",
        lambda sym, version, evidence, root: analyzer._prepare_analysis(sym, version, evidence),
    )
    dest = c.post("/analyze/600519?view=stock", follow_redirects=False).headers["location"]
    task = _finish(dest.split("=")[-1])
    assert task["status"] == "error"
    path = URL + "/" + task["draft_key"]
    assert path in c.get(dest).text
    assert "字符串数值越界" in c.get(path).text
    assert ai_quality.stats()["normalized"] == 1
    with db.get_db() as conn:
        assert conn.execute("SELECT count(*) FROM analyses").fetchone()[0] == 1
    with monkeypatch.context() as other:
        other.setenv("DB_PATH", str(tmp_db.with_name("unrelated.db")))
        get_settings.cache_clear()
        db.init_db()
        assert task["draft_key"] not in c.get("/jobs/status").text
    get_settings.cache_clear()


def test_quality_rates_and_specific_chinese_fields(tmp_db):
    c = TestClient(app)
    empty = c.get(URL).text
    assert empty.count("<b>—</b>") == 3
    for reason in ("缺失", "为空", "字符串数值越界或缺少百分号"):
        key = ai_quality.record(
            "000678",
            model="A",
            strategy_version="v1",
            status="failed",
            reason="证据校验失败，confidence " + reason,
        )
        detail = c.get(URL + "/" + key).text
        assert "模型置信度" + reason in detail and "confidence" not in detail
    ai_quality.record("000678", model="A", strategy_version="v1", status="verified")
    ai_quality.record("000678", model="B", strategy_version="v1", status="partial")
    html = c.get(URL).text
    assert "首次通过率 <b>20.0%" in html and "格式错误率 <b>60.0%" in html
    assert "证据问题比例 <b>20.0%" in html and "分母" in html and "可能重叠" in html
    assert "首次通过率 <b>25.0%" in html and "格式错误率 <b>75.0%" in html
    assert "证据问题比例 <b>100.0%" in html and "confidence" not in html
