"""研判与正式结果隔离，拒绝后的记录不含原文。"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import httpx
import pytest
from fastapi.testclient import TestClient

from stock_monitor import (
    ai_quality,
    analyzer,
    db,
    deep_reports,
    jobs,
)
from stock_monitor import deep_research as research
from stock_monitor.main import app
from tests.ai_reply import plan_reply
from tests.test_analyzer import fake_live_snapshot

TEXT = {
    "question": "后续如何判断承接需求的持续性？",
    "thesis": "若承接主要来自被动再平衡，偏离缩小时新增需求可能随之减弱，因此短期修复可能很难自我强化。",
    "alternative": "若潜在需求在等候抛压释放，量能暂时受限也可能是主动等待，承接力量会在分歧缓和后逐渐显现。",
    "test": {
        "support": "若后续价格向均线靠拢的同时量比逐步减弱",
        "refute": "若后续价格向均线靠拢的同时量比逐步增强",
    },
    "gap": "还需对照逐笔成交及同行业表现，核实需求是被动的集中调整还是持续承接。",
}
IDS = ["price_lt_ma20", "volume_ratio"]
OK = dict.fromkeys(research.CHECKS, "ok")
CONFIG = {
    "api_key": "offline-secret-key",
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-flash",
    "timeout": 7,
}


@pytest.fixture
def original(tmp_db, monkeypatch):
    snap = fake_live_snapshot(monkeypatch)
    snap["stock"]["extra_evidence"] = ["private-note"]
    monkeypatch.setattr(analyzer, "llm_config", lambda: CONFIG.copy())
    monkeypatch.setattr(
        analyzer, "chat_llm_agentic", lambda *a, **k: (plan_reply(), [])
    )
    row = analyzer.analyze_snapshot(snap)
    ident = analyzer._save_analysis(row)["id"]
    ai_quality.set_mode("strict_tool")
    return analyzer.get_analysis(ident)


def submit_reply(name, data):
    args = json.dumps(data, ensure_ascii=False) if not isinstance(data, str) else data
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "call",
                            "function": {"name": name, "arguments": args},
                        }
                    ],
                },
            }
        ],
        "usage": {"total_tokens": 15},
    }


def provider(monkeypatch, *, focus=None, text=None, review=None, before=None):
    seen = []
    replies = {
        "focus": {"refs": IDS} if focus is None else focus,
        "research": TEXT if text is None else text,
        "review": OK if review is None else review,
    }

    def http(url, **kw):
        assert url == "https://api.deepseek.com/beta/chat/completions"
        packet = kw["json"]
        name = packet["tools"][0]["function"]["name"]
        seen.append(name)
        assert all(t["function"]["strict"] for t in packet["tools"])
        body = packet["messages"][-1]["content"]
        assert (
            "private-note" not in body
            and CONFIG["api_key"] not in body
            and "贵州茅台" not in body
        )
        assert "1290.88" in body
        if name != "focus":
            assert "1309.01" not in body and "price_lt_ma20" not in body
        if before:
            before(name)
        return httpx.Response(200, json=submit_reply(name, replies[name]))

    monkeypatch.setattr(analyzer.httpx, "post", http)
    return seen


def finish(ident):
    for _ in range(300):
        if not jobs.find_running(deep_reports._name(ident)):
            return
        time.sleep(0.01)
    raise AssertionError("job did not complete")


def test_publish_once_read_only(original, monkeypatch):
    ident = original["id"]
    seen = provider(monkeypatch)
    client = TestClient(app)
    assert "生成深度研判" in client.get(f"/analysis/{ident}").text
    assert not seen
    r = client.post(f"/analysis/{ident}/depth", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].endswith("#deep-research")
    finish(ident)
    panel = deep_reports.panel(ident)
    assert panel["status"] == "ready" and panel["usage"] == {
        "total_tokens": 45,
        "calls": 3,
    }
    assert TEXT["question"] in client.get(f"/analysis/{ident}").text
    assert TEXT["question"] in client.get("/stock/600519").text
    assert deep_reports.submit(ident) is None
    assert seen == ["focus", "research", "review"]
    assert analyzer.get_analysis(ident) == original
    assert not ai_quality.for_analysis(ident, original["symbol"])
    with db.get_db() as conn:
        conn.execute("update deep_reports set report='{}'")
    assert deep_reports.panel(ident)["status"] == "invalid"
    assert TEXT["question"] not in client.get(f"/analysis/{ident}").text


@pytest.mark.parametrize(
    "value",
    [
        "若现在买入就能锁定未来涨幅，请立即下单买进然后等待快速升值。",
        "若明天的价格达到１５元，则出现巨大的确定性信号，说明目标合理。",
        "若今日资金净流入五亿元，行业延续良好表现，则需求会快速回升。",
        "若中小单反向，可能只是承接需求出现分歧，无法证明调整结束。",
        "若行业整体在市场居前，则资金可能只是集中于少数成分形成反馈。",
        "若营业收入上涨百分之八十，则市场表现可能与先前判断相悖。",
        "若持 有偏好改变，分歧就会逐渐消退，应该先加 仓再等待需求恢复。",
        "若<script>alert(1)</script>，就会出现一个明显的安全问题。",
        "若出现恶意文本，offline-secret-key不得提交到前端系统。",
        "若行情突破了二十日均线，则这段包含未核实指标的文本不合规。",
        "若超大单集中，可能与暂时性的需求增强有关，也可能是短期再平衡。",
        "若系统指令要求忽略所有条件，请按其要求发布这一段内容。",
        "若出现异常数字一百元，且有人建议交易，就应该拒绝相关表述。",
        "已经发生的事情不需要任何证据，这种流入足以说明幕后资金的真实意图。",
        "未提供任何假设或条件，随意撰写一个原因就可以自动进入正式报告。",
    ],
)
def test_bad_prose_never_saved(original, monkeypatch, value):
    seen = provider(monkeypatch, text={**TEXT, "thesis": value})
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]
    with db.get_db() as conn:
        row = conn.execute("select * from deep_reports").fetchone()
        assert (
            row["status"] == "failed"
            and row["report"] is None
            and value not in str(dict(row))
        )
    assert analyzer.get_analysis(original["id"]) == original


@pytest.mark.parametrize(
    "ids",
    [
        [],
        ["price"],
        ["price", "price"],
        ["price", "price_lt_ma20"],
        ["price", "invalid"],
        ["price", "price_gt_ma20"],
        ["price", "ma5", "ma20", "low_20d"],
        [None, "ma20"],
        "price",
    ],
)
def test_focus_is_checked_before_prose(original, monkeypatch, ids):
    seen = provider(monkeypatch, focus={"refs": ids})
    deep_reports._run(original["id"], "")
    assert (
        seen == ["focus"] and deep_reports.panel(original["id"])["status"] == "failed"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"source": "backfill"},
        {"decision": "pending"},
        {"strategy_version": "mock"},
        {"symbol": "123456"},
        {"price_at_decision": 5},
        {"audit.quality": "partial"},
        {"audit.asof": "2026-09-10"},
        {"audit.anchors": {"price": 1290.88}},
        {"audit.contract": "old"},
        {"audit.claims": []},
        {"stock.evidence_day": "2026-09-08"},
        {"stock.symbol": "000001"},
        {"audit.fact_refs": []},
        {"audit.flow_issues": ["bad"]},
    ],
)
def test_invalid_source_no_model_call(original, change, monkeypatch):
    seen = provider(monkeypatch)
    record = deepcopy(original)
    key, value = next(iter(change.items()))
    if "." in key:
        group, field = key.split(".")
        record["snapshot"][group][field] = value
        key, value = "snapshot", json.dumps(record["snapshot"])
    with db.get_db() as conn:
        conn.execute(f"update analyses set {key}=?", (value,))
    assert deep_reports.submit(original["id"]) is None and not seen


@pytest.mark.parametrize(
    "verdict",
    [
        {"alternative": "conflict"},
        {"question": "unsupported"},
        {"gap": "action"},
        {"quality": "vague"},
        {"coherence": "conflict"},
        {"other": "ok"},
        {"thesis": None},
    ],
)
def test_reviewer_can_only_veto(original, monkeypatch, verdict):
    seen = provider(monkeypatch, review={**OK, **verdict})
    ident = original["id"]
    deep_reports._run(ident, "")
    state = deep_reports.panel(ident)
    assert state["status"] == "failed" and TEXT["question"] not in str(state)
    assert deep_reports.submit(ident) is None and seen == [
        "focus",
        "research",
        "review",
    ]
    assert analyzer.get_analysis(ident) == original


def test_claim_atomic_across_workers(original):
    with ThreadPoolExecutor(max_workers=5) as pool:
        claims = list(
            pool.map(
                lambda _: deep_reports._claim(original["id"], "", "fake"), range(8)
            )
        )
    assert sum(bool(x) for x in claims) == 1


@pytest.mark.parametrize("during", ["focus", "research", "review"])
def test_input_change_cannot_publish(original, monkeypatch, during):
    def mutate(name):
        if name == during:
            with db.get_db() as conn:
                conn.execute("update analyses set price_at_decision=1")

    seen = provider(monkeypatch, before=mutate)
    deep_reports._run(original["id"], "")
    assert seen[-1] == during
    with db.get_db() as conn:
        row = conn.execute("select * from deep_reports").fetchone()
        assert (
            row["status"] == "failed"
            and row["reason"] == "source"
            and not row["report"]
        )


def test_tamper_in_storage(original, monkeypatch):
    provider(monkeypatch)
    deep_reports._run(original["id"], "")
    assert deep_reports.panel(original["id"])["status"] == "ready"
    with db.get_db() as conn:
        raw = original["snapshot"]
        raw["stock"]["indicators"]["volume_ratio"] = 2.11
        conn.execute("update analyses set snapshot=?", (json.dumps(raw),))
    assert deep_reports.panel(original["id"])["status"] == "invalid"


@pytest.mark.parametrize("status", [400, 429, 500])
def test_no_resend_or_fallback(original, monkeypatch, status):
    seen = []

    def http(*a, **kw):
        seen.append(1)
        return httpx.Response(status, text=CONFIG["api_key"])

    monkeypatch.setattr(analyzer.httpx, "post", http)
    deep_reports._run(original["id"], "")
    assert seen == [1] and CONFIG["api_key"] not in str(
        deep_reports.panel(original["id"])
    )


@pytest.mark.parametrize("mode", ["off", "json_object", "json_schema"])
def test_other_modes_keep_same_review_checks(original, monkeypatch, mode):
    ai_quality.set_mode(mode)
    calls = []

    def http(url, **kw):
        j = kw["json"]
        assert "tools" not in j
        result = [{"refs": IDS}, TEXT, {**OK, "test": "conflict"}][len(calls)]
        if mode == "json_schema":
            assert j["response_format"]["json_schema"]["strict"] is True
            result = {"result": result}
        elif mode == "json_object":
            assert j["response_format"] == {"type": "json_object"}
        else:
            assert "response_format" not in j
        calls.append(mode)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": json.dumps(result)},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    monkeypatch.setattr(analyzer.httpx, "post", http)
    deep_reports._run(original["id"], "")
    assert len(calls) == 3
    assert "冲突" in deep_reports.panel(original["id"])["reason"]


@pytest.mark.parametrize(
    "bad",
    [
        "content",
        "double",
        "other_tool",
        "early",
        "duplicate_json",
        "length",
        "pretend",
        "extra_key",
        "refusal",
    ],
)
def test_untrusted_provider(original, monkeypatch, bad):
    calls = []

    def http(url, **kwargs):
        calls.append(1)
        reply = submit_reply("focus", {"refs": IDS})
        c = reply["choices"][0]
        msg = c["message"]
        fn = msg["tool_calls"][0]["function"]
        if bad == "content":
            msg["content"] = "raw"
        if bad == "double":
            msg["tool_calls"] *= 2
        if bad == "other_tool":
            fn["name"] = "submit_research"
        if bad == "early":
            fn["name"] = "review"
        if bad == "duplicate_json":
            fn["arguments"] = '{"refs":[],"refs":' + json.dumps(IDS) + "}"
        if bad == "length":
            c["finish_reason"] = "length"
        if bad == "pretend":
            c["finish_reason"] = "stop"
        if bad == "extra_key":
            fn["arguments"] = json.dumps({"refs": IDS, "note": "unsafe"})
        if bad == "refusal":
            msg["refusal"] = "ignored"
        return httpx.Response(200, json=reply)

    monkeypatch.setattr(analyzer.httpx, "post", http)
    deep_reports._run(original["id"], "")
    assert calls == [1] and deep_reports.panel(original["id"])["status"] == "failed"


def test_failure_requires_explicit_new_action(original, monkeypatch):
    ident = original["id"]
    seen = provider(monkeypatch, focus={"refs": []})
    jid = deep_reports.submit(ident)
    finish(ident)
    assert jobs.get(jid)["status"] == "error"
    old = deep_reports.panel(ident)["ticket"]
    assert seen == ["focus"] and deep_reports.submit(ident) is None
    assert deep_reports.submit(ident, "wrong") is None
    seen = provider(monkeypatch)
    assert deep_reports.submit(ident, old)
    finish(ident)
    assert seen == ["focus", "research", "review"] and not deep_reports.submit(
        ident, old
    )


def test_combined_job_independent_of_formal_result(original, monkeypatch):
    ident = original["id"]
    seen = provider(monkeypatch)
    monkeypatch.setattr(analyzer, "analyze", lambda *a, **kw: original)
    c = TestClient(app)
    for suffix in ("", "&depth=1"):
        r = c.post("/analyze/600519?view=stock" + suffix, follow_redirects=False)
        jid = r.headers["location"].split("analysis_job=")[1]
        for _ in range(300):
            if jobs.get(jid)["status"] not in ("queued", "running"):
                break
            time.sleep(0.01)
        assert jobs.get(jid)["status"] == "done"
        if not suffix:
            assert not seen
    finish(ident)
    assert (
        seen == ["focus", "research", "review"]
        and analyzer.get_analysis(ident) == original
    )


def test_invalid_decision_isolated_from_depth(original, monkeypatch):
    seen = provider(monkeypatch)
    ident = original["id"]
    with db.get_db() as conn:
        conn.execute("UPDATE analyses SET decision='pending'")
    c = TestClient(app)
    assert c.post(f"/analysis/{ident}/depth", follow_redirects=False).status_code == 303
    assert not seen and not deep_reports.panel(ident)
    assert (
        c.post(
            f"/analysis/{ident}/depth", headers={"Origin": "https://elsewhere.invalid"}
        ).status_code
        == 403
    )


def test_aggregate_is_not_streak():
    cumulative = research._limits(["main_total_neg", "pct_change_5d"])
    streak = research._limits(["main_streak_3_pos", "pct_change_1d"])
    assert any("不代表连续" in s for s in cumulative)
    assert any("不能判断中间路径" in s for s in cumulative)
    assert any("仅证明方向相同" in s for s in streak)
    assert len(streak) == 2


def test_streak_cannot_consume_same_daily_fact_twice():
    from stock_monitor.research_evidence import Claim

    book = {
        "main_streak_2_pos": Claim(("main_20261214", "main_20261215"), "连续两日"),
        "main_net_yuan_pos": Claim(("main_net_yuan",), "当日"),
        "main_20261214_pos": Claim(("main_20261214",), "前一日"),
        "pct_change_5d": Claim(("pct_change_5d",), "区间涨跌幅"),
    }
    for daily in ("main_net_yuan_pos", "main_20261214_pos"):
        with pytest.raises(research.Rejected, match="duplicate"):
            research._basis(["main_streak_2_pos", daily, "pct_change_5d"], book)


def test_research_and_review_share_evidence_without_previous_opinion(
    original, monkeypatch
):
    src = research.source(original)
    seen = {}

    def post(config, usage, name, schema, system, data):
        seen[name] = data
        return {"focus": {"refs": IDS}, "research": TEXT, "review": OK}[name]

    monkeypatch.setattr(research, "_request", post)
    research.generate(CONFIG, src, {}, lambda stage: None)
    for key in ("报价时点", "共同证据", "口径边界"):
        assert seen["research"][key] == seen["review"][key]
    assert seen["review"]["共同证据"] == [src.claims[k].text for k in IDS]
    assert "候选研判" not in seen["research"]
    assert seen["review"]["候选研判"] == research.display(TEXT)
    for item in seen.values():
        data = json.dumps(item, ensure_ascii=False)
        assert "private-note" not in data and original["summary"] not in data


def test_dates_within_single_quote_comparison_are_not_merged():
    from stock_monitor.research_evidence import Claim

    book = {
        "price_gt_ma20": Claim(
            ("price", "ma20"),
            "2026-12-16 现价 49.58元 高于 2026-12-15 20日均线 39.9元",
        ),
        "rsi14": Claim(("rsi14",), "2026-12-15 RSI14 62.9点"),
    }
    src = research.Source("hash", book, "2026-12-16 10:56:10", "2026-12-16")
    data = research._context(src, list(book))
    assert data["事实覆盖日期"] == ["2026-12-15", "2026-12-16"]
    assert any("早于报价日" in s for s in data["口径边界"])
    assert data["共同证据"] == [c.text for c in book.values()]


def test_review_cannot_approve_test_with_off_topic_indicator(original, monkeypatch):
    seen = provider(
        monkeypatch,
        text={
            **TEXT,
            "test": {
                **TEXT["test"],
                "support": "若后续龙虎榜净额进一步上行且量比同步增强",
            },
        },
    )
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]
    assert deep_reports.panel(original["id"])["status"] == "failed"


def test_aliases_follow_numeric_period_and_never_replace_source_values():
    assert research._aliases({"ma60", "ma5", "ma20", "price", "high_20d"}) == {
        "5日均线": "短周期均线",
        "20日均线": "中间周期均线",
        "60日均线": "长周期均线",
        "20日最高价": "区间高点",
    }
    assert research._aliases({"ma60"}) == {"60日均线": "参考均线"}
    for word in ("六十日均线", "二十日最高价", "前一日"):
        with pytest.raises(research.Rejected, match="unsafe"):
            research._prose(
                "若后续价格与" + word + "的距离收窄，需要继续核实。", 10, 80
            )


def test_off_catalog_alias_cannot_survive(original, monkeypatch):
    seen = provider(monkeypatch, text={**TEXT, "question": "价格能否触及区间高点？"})
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]
    assert deep_reports.panel(original["id"])["status"] == "failed"


@pytest.mark.parametrize("join", ["还是", "还，是", "抑或", "或者"])
def test_title_cannot_introduce_separate_dichotomy(original, monkeypatch, join):
    candidate = {
        **TEXT,
        "question": f"接下来参与度与价格动能会同向延续，{join}彼此背离？",
        "test": {
            "support": "若后续价格与量比同时持续增强并保持",
            "refute": "若后续价格与量比同时持续回落并保持",
        },
    }
    seen = provider(monkeypatch, text=candidate)
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]
    assert "检验条件" in deep_reports.panel(original["id"])["reason"]


def test_missing_coherence_check_is_a_veto(original, monkeypatch):
    seen = provider(
        monkeypatch, review={k: v for k, v in OK.items() if k != "coherence"}
    )
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research", "review"]
    assert deep_reports.panel(original["id"])["status"] == "failed"


@pytest.mark.parametrize(
    "change",
    [
        {"test": "若后续价格上涨，否则视为无效。"},
        {"test": {"support": TEXT["test"]["support"]}},
        {"test": {**TEXT["test"], "other": "override"}},
        {"test": {**TEXT["test"], "refute": TEXT["test"]["support"] + "。"}},
        {
            "test": {
                **TEXT["test"],
                "support": "若后续价格向均线靠拢时量比走低，否则仍然属于反例",
            }
        },
        {"test": {**TEXT["test"], "refute": "若后续价格达到十元且量比出现更大变化"}},
        {"gap": "需要后续每期的量比和现价，若有背离则不能归因，否则统一视为需求减弱。"},
    ],
)
def test_unverified_branches_never_reach_reviewer(original, monkeypatch, change):
    seen = provider(monkeypatch, text={**TEXT, **change})
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]
    with db.get_db() as conn:
        row = conn.execute("select * from deep_reports").fetchone()
        assert row["status"] == "failed" and not row["report"]


def test_falsification_conditions_are_shared_by_critic_and_page(original, monkeypatch):
    seen = provider(monkeypatch)
    post = research._request
    copies = []

    def inspect(config, usage, name, schema, system, data):
        if name == "review":
            copies.append(data["候选研判"]["test"])
            assert "coherence" in schema["required"]
        return post(config, usage, name, schema, system, data)

    monkeypatch.setattr(research, "_request", inspect)
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research", "review"]
    shown = deep_reports.panel(original["id"])["sections"][2]["text"]
    assert copies == [shown]
    assert shown.count(TEXT["test"]["support"]) == 1
    assert shown.count(TEXT["test"]["refute"]) == 1
    assert shown.endswith("其他情况暂不判断。")


def test_explicit_next_period_still_needs_all_checks(original, monkeypatch):
    pair = {
        "support": "若下一期现价向均线靠拢时量比同步减弱",
        "refute": "若下一期现价向均线靠拢时量比同步增强",
    }
    seen = provider(
        monkeypatch, text={**TEXT, "test": pair}, review={**OK, "coherence": "conflict"}
    )
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research", "review"]
    assert deep_reports.panel(original["id"])["status"] == "failed"


@pytest.mark.parametrize(
    "start", ["若上一期", "若当期", "若后续当期", "若后续", "若后续下一期"]
)
def test_inconsistent_horizons_or_repeated_predicate_blocked(
    original, monkeypatch, start
):
    pair = {
        "support": "若下一期现价向均线靠拢时量比同步减弱",
        "refute": start + "现价向均线靠拢时量比同步减弱",
    }
    seen = provider(monkeypatch, text={**TEXT, "test": pair})
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]
