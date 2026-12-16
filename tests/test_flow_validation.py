"""资金连续性只依据同标的、相邻交易日，缺证据时保留可核实的研究资料。"""

import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer
from stock_monitor.datasource import history
from stock_monitor.db import get_db
from stock_monitor.main import app
from stock_monitor.review import stats, triggers
from tests.ai_reply import reply
from tests.test_analyzer import fake_live_snapshot
from tests.ai_reply import plan_reply, replay_text as run

DAYS = [f"2026-09-0{day}" for day in (3, 4, 7, 8, 9)]
# 覆盖先流出两日再转正的形态，交易时钟沿用隔离行情夹具。
FLOWS = [-51537750, 213660037, -99075785, -124354697, 45935587]


def snapshot(monkeypatch, flows=FLOWS):
    snap = fake_live_snapshot(monkeypatch)
    monkeypatch.setattr(history, "closed_days", lambda: DAYS.copy())
    snap["stock"]["fund_flow"] = [
        {"date": day, "main_net": value, "source": "东财"}
        for day, value in zip(DAYS, flows)
        if value is not None
    ]
    return snap


@pytest.mark.parametrize(
    "text",
    [
        "连续下跌，今日主力净流入4593.6万元",
        "主力今天净流入，价格连续三日承压",
        "股价连续两日回落但今日主力净流入",
        "若主力资金连续3日净流出则需重新评估",
        "关注后续主力资金能否持续流入",
        "资金并未连续两日净流入",
        "主力未连续净流入",
        "不能证明资金持续流入",
        "主力净流入持续性待验证",
        "如资金持续流出则观察风险",
        "未见主力资金持续净流出",
        "主力资金流入并不连续",
        "主力资金近5日累计净流出",
        "主力连续两日净流出后今日转为净流入",
        "此前连续两天主力净流出，今日主力净流入",
        "连续跌破均线，需等待买入信号，主力今日流入",
    ],
)
def test_not_a_current_streak(monkeypatch, text):
    r = run(monkeypatch, snapshot(monkeypatch), reply(summary=text))
    assert r["summary"] == text
    assert r["snapshot"]["audit"]["quality"] == "verified"


@pytest.mark.parametrize("field", ["summary", "risks", "counterevidence", "change_reason", "reasons"])
def test_unverified_claim_is_removed_and_cannot_activate_buy(monkeypatch, field):
    bad = "近20日回撤，主力连续3日净流入"
    value = {"risks": [bad], "reasons": ["报价1290.88", "MA20为1305.17", bad]}.get(field, bad)
    r = run(monkeypatch, snapshot(monkeypatch), reply("buy", **{field: value}))
    assert r["decision"] == "pending" and r["confidence"] is None
    assert not r["entry_trigger"] and not r["holder_action"] and not r["suggested_position"]
    audit = r["snapshot"]["audit"]
    assert audit["quality"] == "partial" and audit["flow_issues"] == [field]
    assert not audit["entry"] and not audit["outlook"]
    assert bad not in str(r) and "4593.56" in r["summary"]


@pytest.mark.parametrize(
    "text",
    [
        "近五日主力均为净流入",
        "连续3日均净流入",
        "近3天主力资金都在流出",
        "主力连续2日净流出",
        "连续两日主力净流入",
        "连续3日净买入",
        "主力资金近五日均为净流入",
        "资金持续净流入",
        "主力净流入已连续3天",
        "连续三日资金呈净流出",
        "若干利好，主力资金连续三日流入",
        "未破前低但主力资金连续三日流入",
    ],
)
def test_wrong_direction_never_becomes_verified(monkeypatch, text):
    r = run(monkeypatch, snapshot(monkeypatch), reply(summary=text))
    assert r["decision"] == "pending" and text not in r["summary"]


@pytest.mark.parametrize(
    "flows,quality",
    [
        ([1, None, -1, 2, 3], "verified"),
        ([1, 2, 3, None, 5], "partial"),
        ([1, 2, 3, 0, 5], "partial"),
        ([1, 2, 3, 4, None], "partial"),
        ([None] * 5, "partial"),
    ],
)
def test_only_claimed_window_matters(monkeypatch, flows, quality):
    snap = snapshot(monkeypatch, flows)
    r = run(monkeypatch, snap, reply(summary="主力资金连续两日净流入"))
    assert r["snapshot"]["audit"]["quality"] == quality


def test_bad_flow_does_not_hide_bad_price(monkeypatch):
    with pytest.raises(analyzer.LLMError, match="数值"):
        run(
            monkeypatch,
            snapshot(monkeypatch),
            reply(summary="主力连续净流入", anchors={"price": 1, "ma20": 2}),
        )


def test_partial_has_a_page_but_never_enters_stats(tmp_db, monkeypatch):
    snap = snapshot(monkeypatch)
    r = run(monkeypatch, snap, reply("buy", summary="主力持续流入"))
    r = analyzer._save_analysis(r)
    with get_db() as db:
        db.execute("UPDATE analyses SET created_at='2026-09-09 17:00:00'")
    assert stats.sample_set()["rows"] == []
    assert triggers.summary()["total"] == 0
    c = TestClient(app)
    page = c.get(f"/analysis/{r['id']}").text
    assert "待核实" in page and "资金" in page and "4593.56" in page
    assert all(t not in page for t in ("主力持续流入", "买入条件", "模型主观信心", "旧记录"))
    assert "待核实" in c.get("/analyses?decision=pending").text
    assert "待核实" in c.get("/stock/600519").text
    monkeypatch.setattr(analyzer, "full_snapshot", lambda _: snap)
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **k: (plan_reply(), []))
    assert analyzer._prepare_analysis("600519", "v1", [])["snapshot"]["audit"]["previous"] is None


def test_stock_result_linked_to_its_own_job(tmp_db, monkeypatch):
    import time
    from stock_monitor import jobs

    monkeypatch.setattr(
        analyzer,
        "analyze",
        lambda symbol: {
            "name": "测试",
            "decision": "pending",
            "confidence": None,
        },
    )
    c = TestClient(app)
    response = c.post("/analyze/000678?view=stock", follow_redirects=False)
    assert response.status_code == 303
    dest = response.headers["location"]
    assert dest.startswith("/stock/000678?analysis_job=") and "msg=" not in dest
    job_id = dest.split("=")[1]
    for _ in range(100):
        finished = next((j for j in jobs.summary()["recent_done"] if j.get("id") == job_id), None)
        if finished:
            break
        time.sleep(0.01)
    assert finished["status"] == "done" and "待核实" in finished["result"]
    assert "0%" not in finished["result"]


def test_verified_streak_keeps_buy_and_trigger(monkeypatch):
    r = run(
        monkeypatch, snapshot(monkeypatch, [None, 1, -2, 1, 1]), reply("buy", summary="主力连续两日净流入")
    )
    assert r["decision"] == "buy" and r["entry_trigger"]
    assert r["snapshot"]["audit"]["quality"] == "verified"
    assert not r["snapshot"]["audit"]["flow_issues"]
