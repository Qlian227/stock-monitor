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
FOCUS = {"anchor": IDS[0], "context": IDS[1:]}
DRAFT = {k: TEXT[k] for k in ("thesis", "alternative")}
DRAFT["experiment"] = {"signal": "price_down", "given": "volume_ratio_up"}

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
        "focus": FOCUS if focus is None else focus,
        "research": DRAFT if text is None else text,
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
    assert panel["question"] in client.get(f"/analysis/{ident}").text
    assert panel["question"] in client.get("/stock/600519").text
    assert deep_reports.submit(ident) is None
    assert seen == ["focus", "research", "review"]
    assert analyzer.get_analysis(ident) == original
    assert not ai_quality.for_analysis(ident, original["symbol"])
    with db.get_db() as conn:
        conn.execute("update deep_reports set report='{}'")
    assert deep_reports.panel(ident)["status"] == "invalid"
    assert panel["question"] not in client.get(f"/analysis/{ident}").text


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
    seen = provider(monkeypatch, text={**DRAFT, "thesis": value})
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
    seen = provider(
        monkeypatch, focus={"anchor": ids[0] if ids else None, "context": ids[1:]}
    )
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
        result = [FOCUS, DRAFT, {**OK, "test": "conflict"}][len(calls)]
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
        reply = submit_reply("focus", FOCUS)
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
            fn["arguments"] = json.dumps({**FOCUS, "note": "unsafe"})
        if bad == "refusal":
            msg["refusal"] = "ignored"
        return httpx.Response(200, json=reply)

    monkeypatch.setattr(analyzer.httpx, "post", http)
    deep_reports._run(original["id"], "")
    assert calls == [1] and deep_reports.panel(original["id"])["status"] == "failed"


def test_failure_requires_explicit_new_action(original, monkeypatch):
    ident = original["id"]
    seen = provider(monkeypatch, focus={"anchor": "price", "context": []})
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
        return {"focus": FOCUS, "research": DRAFT, "review": OK}[name]

    monkeypatch.setattr(research, "_request", post)
    research.generate(CONFIG, src, {}, lambda stage: None)
    for key in ("报价时点", "共同证据", "口径边界"):
        assert seen["research"][key] == seen["review"][key]
    assert seen["review"]["共同证据"] == [src.claims[k].text for k in IDS]
    assert "候选研判" not in seen["research"]
    assert seen["review"]["候选研判"] == {
        k: v
        for k, v in research.display(
            research.compile_study(DRAFT, IDS, src.claims)
        ).items()
        if k != "refs"
    }
    assert "question" not in DRAFT and "test" not in DRAFT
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
    assert "结构" in deep_reports.panel(original["id"])["reason"]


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
    with pytest.raises(research.Rejected):
        research.validate(
            {**TEXT, "refs": IDS, **change}, research.source(original).claims
        )
    seen = provider(monkeypatch, text={**DRAFT, **change})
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
    assert shown.count("现价较基准下降") == 1
    assert shown.count("现价较基准上升") == 1
    assert shown.count("量比较基准上升") == 2
    assert shown.endswith("其他情况暂不判断。")


def test_explicit_next_period_still_needs_all_checks(original, monkeypatch):
    pair = {
        "support": "若下一期现价向均线靠拢时量比同步减弱",
        "refute": "若下一期现价向均线靠拢时量比同步增强",
    }
    research.validate(
        {**TEXT, "refs": IDS, "test": pair}, research.source(original).claims
    )
    seen = provider(monkeypatch, text=DRAFT, review={**OK, "coherence": "conflict"})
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
    with pytest.raises(research.Rejected):
        research.validate(
            {**TEXT, "refs": IDS, "test": pair}, research.source(original).claims
        )
    seen = provider(monkeypatch, text={**TEXT, "test": pair})
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]


@pytest.mark.parametrize(
    "patch",
    [
        {"signal": "volume_ratio_down", "given": "volume_ratio_up"},
        {"signal": "price_down", "given": "price_up"},
        {"given": "not_cited_up"},
        {"signal": "rsi14_up"},
        {"given": None},
        {"given": "none", "refute": "opposite"},
        {"signal": ["price_up"]},
    ],
)
def test_experiment_cannot_introduce_evidence_or_self_condition(
    original, monkeypatch, patch
):
    seen = provider(
        monkeypatch, text={**DRAFT, "experiment": {**DRAFT["experiment"], **patch}}
    )
    ident = original["id"]
    deep_reports._run(ident, "")
    assert seen == ["focus", "research"]
    assert deep_reports.panel(ident)["status"] == "failed"


def test_deep_compiler_uses_cited_labels_only(original):
    book = research.source(original).claims
    assert research.indicators(IDS, book) == {
        "price": "现价",
        "volume_ratio": "量比",
    }
    for key, label in research.indicators(IDS, book).items():
        if key not in research._OUTCOMES:
            continue
        for side, inverse in [("up", "down"), ("down", "up")]:
            a, b = [
                research.compile_study(
                    {
                        **DRAFT,
                        "experiment": {
                            "signal": key + "_" + direction,
                            "given": "none",
                        },
                    },
                    IDS,
                    book,
                )
                for direction in (side, inverse)
            ]
            assert a["test"]["support"] == b["test"]["refute"]
            assert a["test"]["refute"] == b["test"]["support"]
            assert label in a["question"]
            research.validate(a, book)


def test_each_attempt_has_an_audit_without_rejected_text(original, monkeypatch):
    ident = original["id"]
    bad = "若在后续承接中买入，有可能将短暂修复错误当成需求已经增长。"
    provider(monkeypatch, text={**DRAFT, "thesis": bad})
    deep_reports._run(ident, "")
    old = deep_reports.panel(ident)
    assert old["status"] == "failed" and old["usage"]["calls"] == 2
    assert "主要解释" in old["diagnostic"] and "交易" in old["diagnostic"]
    provider(monkeypatch)
    deep_reports._run(ident, old["ticket"])
    with db.get_db() as conn:
        log = [
            dict(x) for x in conn.execute("select * from deep_attempts order by rowid")
        ]
    assert [(r["status"], r["stage"]) for r in log] == [
        ("failed", "research"),
        ("ready", "review"),
    ]
    assert bad not in str(log) and CONFIG["api_key"] not in str(log)
    assert deep_reports.panel(ident)["attempt_count"] == 2


def test_formal_completion_is_not_a_deep_success(original, monkeypatch):
    ident = original["id"]
    provider(monkeypatch, review={**OK, "question": "unsupported"})
    monkeypatch.setattr(analyzer, "analyze", lambda *a, **kw: original)
    client = TestClient(app)
    r = client.post("/analyze/600519?view=stock&depth=1", follow_redirects=False)
    jid = r.headers["location"].split("analysis_job=")[1]
    for _ in range(300):
        if jobs.get(jid)["status"] not in ("queued", "running"):
            break
        time.sleep(0.01)
    finish(ident)
    status = client.get("/jobs/status").json()["recent_done"]
    first = next(i for i in status if i["id"] == jid)
    second = next(i for i in status if i["name"] == deep_reports._name(ident))
    assert first["status"] == "done" and first["depth_id"] == ident
    assert second["status"] == "error"
    page = client.get(f"/analysis/{ident}").text
    assert "未发布本次研判" in page and "语义复核" in page and "核心问题" in page
    assert "3 次请求" in page and "研究假设</span>" not in page
    assert original == analyzer.get_analysis(ident)


@pytest.mark.parametrize("lost", ["key", "source", "ticket"])
def test_unpublished_job_cannot_finish_green(original, monkeypatch, lost):
    ident = original["id"]
    seen = provider(monkeypatch)
    if lost == "key":
        monkeypatch.setattr(analyzer, "llm_config", dict)
    if lost == "source":
        monkeypatch.setattr(deep_reports, "_claim", lambda *args: None)
    if lost == "ticket":

        def replace_ticket(stage):
            if stage == "review":
                with db.get_db() as conn:
                    conn.execute(
                        "UPDATE deep_reports SET ticket='new' WHERE analysis_id=?",
                        (ident,),
                    )

        seen = provider(monkeypatch, before=replace_ticket)
    jid = jobs.submit(
        deep_reports._name(ident),
        lambda: deep_reports._run(ident, ""),
        resources=("llm",),
    )
    finish(ident)
    assert jobs.get(jid)["status"] == "error"
    assert len(seen) == (3 if lost == "ticket" else 0)
    assert analyzer.get_analysis(ident) == original


def test_history_tracks_verified_refs_and_every_veto(original, monkeypatch):
    ident = original["id"]
    provider(
        monkeypatch,
        focus={"anchor": IDS[0], "context": [IDS[1]]},
        review={**OK, "thesis": "unsupported", "quality": "vague"},
    )
    deep_reports._run(ident, "")
    with db.get_db() as conn:
        row = dict(conn.execute("SELECT * FROM deep_attempts").fetchone())
    audit = json.loads(row["audit"])
    assert audit["refs"] == sorted(IDS)
    assert audit["checks"] == {**OK, "thesis": "unsupported", "quality": "vague"}
    assert TEXT["thesis"] not in str(row)
    panel = deep_reports.panel(ident)
    assert len(panel["vetoes"]) == 2
    assert panel["evidence"] == [
        research.source(original).claims[k].text for k in sorted(IDS)
    ]
    html = TestClient(app).get(f"/analysis/{ident}").text
    assert (
        "整体论证" in html
        and "主要解释" in html
        and "未发布" in html
        and TEXT["thesis"] not in html
    )


def test_observation_does_not_prove_the_mechanism(original):
    book = research.source(original).claims
    shown = research.display(research.compile_study(DRAFT, IDS, book))["test"]
    assert "推翻主要解释" not in shown and "预期" in shown
    assert "不可" in research.TIMING


def test_rolling_window_is_not_an_outcome_even_when_all_review_checks_pass(
    original, monkeypatch
):
    import pandas as pd

    from stock_monitor.indicators import moving_average

    # 相同现价、相同均线、相同下期收盘，不同的移出项导致方向相反。
    series = [
        moving_average(pd.Series([first, 20 - first] + [10] * 19), 20)
        for first in (8, 12)
    ]
    assert series[0].iloc[-2] == series[1].iloc[-2] == 10
    assert series[0].iloc[-1] > 10 > series[1].iloc[-1]
    seen = provider(
        monkeypatch,
        text={**DRAFT, "experiment": {"signal": "ma20_up", "given": "none"}},
    )
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]
    assert deep_reports.panel(original["id"])["status"] == "failed"


@pytest.mark.parametrize(
    "prose",
    [
        "若短期需求修复，则后续新增成交会抬高较短周期均线，下一期现价或因而上升。",
        "若区间回落后出现短暂修复，参考均线仍随滞后价格下移，现价与参考均线的差距尚未收敛。",
    ],
)
def test_unsupported_moving_average_path_fails_locally(original, monkeypatch, prose):
    seen = provider(monkeypatch, text={**DRAFT, "thesis": prose})
    deep_reports._run(original["id"], "")
    assert seen == ["focus", "research"]
    assert deep_reports.panel(original["id"])["status"] == "failed"


def test_non_stock_and_rolling_reads_are_context_only(original):
    from stock_monitor.research_evidence import Claim

    book = {
        **research.source(original).claims,
        "industry_net_pos": Claim(("industry_net",), "2026-09-09 行业主力净额 +10元"),
    }
    for key in ("industry_net", "ma20", "volume_ratio"):
        ids = ["price_lt_ma20", "industry_net_pos", "volume_ratio"]
        with pytest.raises(research.Rejected):
            research.compile_study(
                {**DRAFT, "experiment": {"signal": key + "_up", "given": "none"}},
                ids,
                book,
            )


def test_signal_and_shared_premise_need_same_baseline_date(original):
    from dataclasses import replace

    book = research.source(original).claims
    book["volume_ratio"] = replace(book["volume_ratio"], day="2026-09-08")
    assert research.indicators(IDS, book) == {"price": "现价"}
    with pytest.raises(research.Rejected, match="scope"):
        research.compile_study(DRAFT, IDS, book)
    day_only = ["pct_change_1d", "volume_ratio"]
    book["pct_change_1d"] = replace(book["pct_change_1d"], day="2026-09-08")
    assert research.indicators(day_only, book) == {
        "pct_change_1d": "单日涨跌幅",
        "volume_ratio": "量比",
    }


def test_missing_observable_outcome_skips_model(original, monkeypatch):
    from dataclasses import replace

    src = research.source(original)
    src = replace(src, claims={k: src.claims[k] for k in ("ma20", "volume_ratio")})
    seen = provider(monkeypatch)
    with pytest.raises(research.Rejected, match="insufficient"):
        research.generate(CONFIG, src, {}, lambda _: None)
    assert not seen


def test_gap_is_derived_and_cannot_be_overridden(original, monkeypatch):
    src = research.source(original)
    writer = {key: DRAFT[key] for key in ("thesis", "alternative", "experiment")}
    study = research.compile_study(writer, IDS, src.claims)
    assert "量比" in study["gap"] and "均线" in study["gap"]
    assert study["gap"] == research.compile_study(writer, IDS[::-1], src.claims)["gap"]
    with pytest.raises(research.Rejected, match="shape"):
        research.compile_study({**writer, "gap": TEXT["gap"]}, IDS, src.claims)
    with pytest.raises(research.Rejected, match="coherence"):
        research.validate({**study, "gap": TEXT["gap"]}, src.claims)
    provider(monkeypatch, text=writer, review={**OK, "gap": "unsupported"})
    deep_reports._run(original["id"], "")
    assert deep_reports.panel(original["id"])["status"] == "failed"


def test_original_facts_survive_model_outage(original, monkeypatch):
    ident = original["id"]
    before = deep_reports.panel(ident)
    assert before["facts"] and any("1290.88" in fact for fact in before["facts"])

    def unavailable(*a, **kw):
        return httpx.Response(503)

    monkeypatch.setattr(analyzer.httpx, "post", unavailable)
    deep_reports._run(ident, "")
    after = deep_reports.panel(ident)
    assert after["status"] == "failed" and before["facts"] == after["facts"]
    assert "sections" not in after
    html = TestClient(app).get(f"/analysis/{ident}").text
    assert "已核实的快照事实" in html and "未发布本次研判" in html
    assert "private-note" not in str(after)


def test_expired_claim_cannot_publish_over_interrupt(original, monkeypatch):
    ident = original["id"]

    def expire(name):
        if name == "review":
            with db.get_db() as conn:
                conn.execute(
                    "UPDATE deep_reports SET updated=0 WHERE analysis_id=?", (ident,)
                )

    provider(monkeypatch, before=expire)
    deep_reports._run(ident, "")
    assert deep_reports.panel(ident)["status"] == "interrupted"
    with db.get_db() as conn:
        assert conn.execute("SELECT report FROM deep_reports").fetchone()[0] is None
        assert (
            conn.execute("SELECT status FROM deep_attempts").fetchone()[0]
            == "interrupted"
        )


def test_corrupt_review_cannot_display_verified_text(original, monkeypatch):
    ident = original["id"]
    provider(monkeypatch)
    deep_reports._run(ident, "")
    with db.get_db() as conn:
        conn.execute("UPDATE deep_attempts SET audit='{}'")
    assert deep_reports.panel(ident)["status"] == "invalid"


def test_recover_dead_worker_preserves_other_live_workers(original, monkeypatch):
    import os

    ident = original["id"]
    src, token = deep_reports._claim(ident, "", "model")
    deep_reports.recover_interrupted()
    assert deep_reports.panel(ident)["status"] == "focus"

    def process_gone(pid, sig):
        assert pid == os.getpid() and sig == 0
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", process_gone)
    deep_reports.recover_interrupted()
    deep_reports.recover_interrupted()
    status = deep_reports.panel(ident)
    assert status["status"] == "interrupted" and status["ticket"] == token
    assert status["attempt_count"] == 1 and not status["usage"]
    assert not deep_reports.submit(ident)
    seen = provider(monkeypatch)
    assert deep_reports.submit(ident, token)
    finish(ident)
    assert seen == ["focus", "research", "review"]
    assert deep_reports.panel(ident)["status"] == "ready"
    assert not deep_reports.submit(ident, token)
    assert research.source(analyzer.get_analysis(ident)) == src


def test_no_publish_without_whole_audit(original, monkeypatch):
    ident = original["id"]

    def incomplete(cfg, src, usage, progress, *, audit):
        progress("review")
        return research.compile_study(DRAFT, IDS, src.claims)

    monkeypatch.setattr(research, "generate", incomplete)
    deep_reports._run(ident, "")
    assert deep_reports.panel(ident)["status"] == "failed"
    with db.get_db() as conn:
        assert conn.execute("select report from deep_reports").fetchone()[0] is None


def test_repeated_reads_do_not_restart_or_change_report(original, monkeypatch):
    ident = original["id"]
    seen = provider(monkeypatch)
    deep_reports._run(ident, "")
    state = deep_reports.panel(ident)
    assert state["status"] == "ready"
    for _ in range(3):
        db.init_db()
        deep_reports.recover_interrupted()
        assert not deep_reports.submit(ident)
        assert deep_reports.panel(ident) == state
    assert seen == ["focus", "research", "review"]


def test_quote_and_last_candle_are_distinct_verified_observations(original):
    row = deepcopy(original)
    stock = row["snapshot"]["stock"]
    spot = stock["spot"]
    spot.update(price_basis="收盘报价")
    result = research.source(row)
    assert "昨收" in result.quote and "-1.41%" in result.quote
    assert result.quote in research.verified_facts(result)
    assert result.quote == research._context(result, IDS)["原始报价核对"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("change", 0),
        ("prev_close", 0),
        ("pct_change", 1.41),
        ("price_basis", "盘中报价"),
        ("code", "000001"),
        ("pct_change", True),
    ],
)
def test_invalid_spot_cannot_supply_extra_return(original, field, value):
    spot = deepcopy(original["snapshot"]["stock"]["spot"])
    spot.update(price_basis="收盘报价")
    spot[field] = value
    assert not research.quote_reference(spot, "600519", "2026-09-09 15:00:00")


def test_independent_drawdown_and_intraday_change():
    spot = {
        "code": "000678",
        "price": 18.46,
        "prev_close": 16.78,
        "change": 1.68,
        "pct_change": 10.01,
        "price_basis": "盘中报价",
    }
    sentence = research.quote_reference(spot, "000678", "2026-12-17 10:43:27")
    assert all(
        part in sentence
        for part in ["10:43:27", "盘中报价", "10.01%", "16.78", "18.46"]
    )
    spot["pct_change"] = -3.34
    assert not research.quote_reference(spot, "000678", "2026-12-17 10:43:27")


@pytest.mark.parametrize(
    "focus",
    [
        {"anchor": "pct_change_1d", "context": ["ma20"]},
        {"anchor": "price", "context": ["pct_change_1d"]},
        {"anchor": "price_lt_ma20", "context": ["price"]},
        {"anchor": "price_lt_ma20", "context": ["ma20"]},
        {"anchor": "price_lt_ma20", "context": ["volume_ratio", "volume_ratio"]},
        {"anchor": "price", "context": ["volume_ratio"], "comment": "extra"},
    ],
)
def test_primary_quote_and_complements_are_checked_before_writing(
    original, monkeypatch, focus
):
    src = research.source(original)
    assert src.quote
    seen = provider(monkeypatch, focus=focus)
    deep_reports._run(original["id"], "")
    assert (
        seen == ["focus"] and deep_reports.panel(original["id"])["status"] == "failed"
    )


def test_anchor_roles_and_quote_sent_to_writer_and_reviewer(original, monkeypatch):
    src = research.source(original)
    calls = {}

    def run(cfg, usage, name, schema, system, data):
        calls[name] = (schema, data)
        return {"focus": FOCUS, "research": DRAFT, "review": OK}[name]

    monkeypatch.setattr(research, "_request", run)
    report = research.generate(CONFIG, src, {}, lambda _: None)
    anchors = calls["focus"][0]["properties"]["anchor"]["enum"]
    assert "price" in anchors and "pct_change_1d" not in anchors
    assert (
        calls["research"][1]["原始报价核对"]
        == calls["review"][1]["原始报价核对"]
        == src.quote
    )
    assert calls["review"][1]["候选研判"]["gap"] == report["gap"]
    assert "gap" not in calls["research"][0]["properties"]


def test_writer_reviews_exact_plan_without_temporal_drift(original, monkeypatch):
    src = research.source(original)
    packets = {}

    def post(cfg, usage, name, schema, system, data):
        packets[name] = data
        return {"focus": FOCUS, "research": DRAFT, "review": OK}[name]

    monkeypatch.setattr(research, "_request", post)
    audit = {}
    report = research.generate(CONFIG, src, {}, lambda _: None, audit=audit)
    writer, review = packets["research"], packets["review"]
    selected = next(
        p for p in writer["检验方案"] if p["experiment"] == report["experiment"]
    )
    assert (
        selected["test"]
        == review["候选研判"]["test"]
        == research.display(report)["test"]
    )
    assert selected["question"] == report["question"]
    assert writer["检验口径"] == review["检验口径"] == research.time_rule(src)
    assert "收盘价" in writer["检验口径"]
    assert deep_reports._approved(report, audit, src)
    report["thesis"] += "后续再议。"
    assert not deep_reports._approved(report, audit, src)


def test_snapshot_stylesheet_is_served_as_css_without_template():
    css = TestClient(app).get("/static/deep-research.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert ".depth-grid" in css.text and ".depth-snapshot" in css.text
    assert "{%" not in css.text and "<section" not in css.text


def test_gap_uses_actual_experiment_instead_of_requiring_unobserved_history(original):
    book = research.source(original).claims
    no_gate = {**DRAFT, "experiment": {"signal": "price_down", "given": "none"}}
    simple = research.compile_study(no_gate, IDS, book)
    assert "现价" in simple["gap"] and "下一" in simple["gap"]
    assert not any(k in simple["gap"] for k in ("成交量", "复算均线", "量比", "窗口"))
    gated = research.compile_study(DRAFT, IDS, book)
    assert "量比" in gated["gap"] and "现价" in gated["gap"]
    assert gated["gap"] != simple["gap"]
    with pytest.raises(research.Rejected, match="coherence"):
        research.validate({**simple, "gap": gated["gap"]}, book)


def test_review_uses_separate_current_and_historical_directions(original, monkeypatch):
    from dataclasses import replace

    from stock_monitor.research_evidence import Claim

    src = research.source(original)
    book = {
        **src.claims,
        "pct_change_1d": Claim(
            ("pct_change_1d",), "2026-12-16 1日涨跌幅 -3.34%", day="2026-12-16"
        ),
        "price": Claim(("price",), "2026-12-17 现价 18.46元", day="2026-12-17"),
    }
    src = replace(
        src,
        claims=book,
        day="2026-12-17",
        quoted="2026-12-17 12:05:15",
        quote="2026-12-17 12:05:15 午间休市报价 18.46元，昨收 16.78元，涨跌额 +1.68元，较昨收 +10.01%",
    )
    calls = {}

    def run(cfg, usage, name, schema, system, data):
        calls[name] = data
        return {
            "focus": {"anchor": "price", "context": ["pct_change_1d"]},
            "research": {
                **DRAFT,
                "experiment": {"signal": "price_down", "given": "none"},
            },
            "review": OK,
        }[name]

    monkeypatch.setattr(research, "_request", run)
    report = research.generate(CONFIG, src, {}, lambda _: None)
    clock = calls["research"]["比较基准"]
    assert clock == calls["review"]["比较基准"]
    assert "2026-12-16" in str(clock) and "2026-12-17" in str(clock)
    assert "上午收盘价" in calls["review"]["检验口径"]
    assert calls["review"]["候选研判"]["gap"] == report["gap"]


@pytest.mark.parametrize("field,word", [("thesis", "上升"), ("alternative", "下降")])
def test_direction_mismatch_is_not_delegated_to_review(original, field, word):
    text = {
        **DRAFT,
        field: f"若暂时性的供需失衡到下一观察时点仍未消散，下一期同口径现价应较基准{word}。",
    }
    with pytest.raises(research.Rejected, match="coherence"):
        research.compile_study(text, IDS, research.source(original).claims)


def test_cross_subject_daily_readings_are_not_price_timing_evidence(
    original, monkeypatch
):
    from dataclasses import replace

    from stock_monitor.research_evidence import Claim

    src = research.source(original)
    src = replace(
        src,
        claims={
            **src.claims,
            "board_pct": Claim(("board_pct",), "行业涨跌幅 +1%", day=src.day),
        },
    )
    seen = []

    def run(cfg, usage, name, schema, system, data):
        seen.append(name)
        assert "board_pct" not in data["补充证据 context"]
        return {"anchor": "price", "context": ["board_pct"]}

    monkeypatch.setattr(research, "_request", run)
    with pytest.raises(research.Rejected, match="refs"):
        research.generate(CONFIG, src, {}, lambda _: None)
    assert seen == ["focus"]
    assert any("行业涨跌幅" in row for row in research.verified_facts(src))
