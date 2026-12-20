from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer, db, intel, intel_facts, jobs, portfolio
from stock_monitor.datasource import disclosure
from stock_monitor.main import app

TIME = datetime(2026, 12, 15, 10, 30, tzinfo=disclosure.CN)
NOW = portfolio.stamp(TIME)
S = "000721"


@pytest.fixture
def account(tmp_db, monkeypatch):
    monkeypatch.setattr(intel, "now_cn", lambda: TIME)
    monkeypatch.setattr(intel, "snapshots", lambda: ({}, {}))
    with db.get_db() as conn:
        conn.execute("INSERT INTO watchlist VALUES(?,?,?,?,?,?)", (S, "示例", 10, 100, "2026-11-01", "2026-11-01"))
    return TestClient(app)


def event(symbol=S, **kw):
    return {
        **dict(
            symbol=symbol,
            kind="test",
            label="放量",
            reason="测试",
            industry="餐饮",
            day=NOW[:10],
            asof=NOW,
            source="本地",
            event_id=symbol,
            stage="watch",
            risk=False,
        ),
        **kw,
    }


def notice():
    return disclosure._item(
        S, "2026-12-15", "示例:重大合同", "2026-12-15 08:30:00", "https://static.cninfo.com.cn/a"
    )


def test_excerpt_and_sources():
    d = disclosure.excerpts("合同金额为人民币1,200.5万元，合同期限：自2026年1月至2027年2月。减持不超过2万股。")
    assert d["amount"] == 12005000 and d["shares"] == 20000 and "2027年" in d["period"]
    assert "金额" in d["amount_quote"]
    assert not disclosure.excerpts("公司总资产100亿元，总股本10亿股")
    assert disclosure.classify("重大合同解除")[1]
    assert disclosure.classify("签署框架协议")[0] == "合作意向"
    assert (
        len(
            intel_facts.relative(
                {"details": d}, dict(annual=300000000, annual_day="2025", free=400000, free_day="2026")
            )
        )
        == 2
    )
    assert not intel_facts.relative({"details": d}, {})
    assert disclosure._item(S, "2026-12-15", "重大合同", "", "x")["key"] == notice()["key"]


def test_private_versions(account):
    n = notice()
    intel.record(S, [n, n, dict(n, key="future", published="2026-12-15 11:00:00")], "巨潮", NOW)
    assert not intel.timeline(S, "2026-12-15 10:29:59")
    assert len(intel.timeline(S, NOW)) == 1
    intel.record(S, [dict(n, details={"period": "两年"})], "东财", "2026-12-15 11:30:00")
    assert "details" not in intel.timeline(S, NOW)[0]
    row = intel.timeline(S, "2026-12-15 11:31:00")[0]
    assert row["first_seen"] == NOW and "两年" in row["details"]["period"]
    assert intel.evidence(S)["counts"] == {1: 1, 3: 1, 7: 1}
    assert len(intel.coverage()) == 2
    assert "重大合同" in "".join(intel.context(S))
    assert "两年" not in account.get("/intel?symbol=" + S).text


def test_quality():
    base = dict(day="2026-09-30", NOTICE_DATE="2026-10-01", TOTAL_OPERATE_INCOME=100, PARENT_NETPROFIT=2, YSTZ=1)
    result = intel_facts.summarize(
        {
            "业绩": [base],
            "现金流": [dict(base, NETCASH_OPERATE=-10)],
            "资产": [dict(base, INVENTORY_RATIO=40)],
            "估值": [dict(base, PE_TTM=100 - i) for i in range(70)],
        },
        "2026-11-01",
    )
    assert len(result["warnings"]) == 3
    assert any("分位" in t for t in result["lines"])
    assert "股东" in result["missing"]
    assert "锁价" in intel_facts.chain("电网设备")["up"]


def test_cooling_budget_and_dedupe(account):
    cfg = {**intel.DEFAULT, "scope": "all", "cap": 1}
    rows = [event(), event("600519"), event("600519", event_id="danger", risk=True)]
    with ThreadPoolExecutor(3) as pool:
        assert sum(pool.map(lambda _: len(intel.ingest(rows, {}, cfg, TIME)), range(3))) == 2
    assert intel.ingest([event(event_id="next")], {}, cfg, TIME) == []
    assert intel.ingest([event(stage="confirmed", event_id="stage")], {}, cfg, TIME)
    assert not intel.ingest([event(event_id="late", day="2026-12-14")], {}, cfg, TIME)
    assert "同行合并" in account.get("/intel?view=merged").text
    assert "冷却合并" in account.get("/intel?view=merged").text
    assert (
        account.post("/intel/review", data=dict(target="event", id=1, result="有帮助", note="验证")).status_code
        == 200
    )
    assert "验证" in account.get("/intel?view=review").text


def test_plans_and_exposure(account):
    payload = dict(
        symbol=S,
        thesis="需求提升",
        theme="消费",
        expected="回款",
        due="2026-12-15",
        floor="9",
        invalid_if="失守前低",
        basis="close",
    )
    assert account.post("/intel/plan", data=payload).status_code == 200
    with db.get_db() as conn:
        conn.execute("UPDATE intel_plan SET created='2026-12-14 08:00:00'")
    watch, plans = portfolio.watchlist(), portfolio.plans()
    daily = dict(
        day=NOW[:10], state="ready", asof="2026-12-15 15:00:00", quotes={S: dict(price=8, industry="餐饮")}
    )
    live = dict(state="ready", market={S: dict(price=8, quote_time=TIME.timestamp())})
    pre = portfolio.check(watch, plans, daily, live, TIME)
    assert len(pre) == 2 and all(e["stage"] == "watch" for e in pre)
    assert not any(
        e["stage"] == "invalid"
        for e in portfolio.check(watch, plans, dict(daily, state="stale"), {}, TIME.replace(hour=17))
    )
    close = portfolio.check(watch, plans, daily, {}, TIME.replace(hour=17))
    assert any(e["stage"] == "invalid" for e in close)
    groups, basis = portfolio.exposure(watch, plans, daily)
    assert {g["kind"] for g in groups} == {"行业", "主题"} and groups[0]["weight"] == 100
    assert "成本" in portfolio.exposure(watch, plans, {})[1]
    assert "消费" in account.get("/intel").text
    assert (
        account.post(
            "/intel/review", data=dict(target="plan", id=plans[S]["id"], symbol=S, result="兑现")
        ).status_code
        == 200
    )
    assert portfolio.plans()[S]["result"] == "兑现"
    with db.get_db() as conn:
        conn.execute("UPDATE watchlist SET quantity=NULL")
    assert not portfolio.plans()


def test_policy_authorization(account, monkeypatch):
    assert account.post("/intel/auto", data={"daily": 1, "consent": "authorize"}).status_code == 422
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "local-fake"})
    assert account.post("/intel/auto", data={"daily": 1}).status_code == 422
    assert account.post("/intel/auto", data={"daily": 1, "consent": "authorize"}).status_code == 200
    called = []
    monkeypatch.setattr(analyzer, "analyze", lambda s, **kw: called.append(s) or {"id": 3})
    intel._auto(event(stage="confirmed", observed=NOW))
    assert not called
    monkeypatch.setattr(intel, "now_cn", lambda: TIME + timedelta(minutes=3))
    candidate, live = prepare_paid(monkeypatch)
    for _ in range(2):
        intel._auto(candidate)
    assert called == [S]
    account.post("/intel/auto", data={"daily": 0})
    assert not intel.policy()["daily"]
    assert "查看报告" in account.get("/intel").text


def test_schedule_and_tick(account, monkeypatch):
    captured = []
    monkeypatch.setattr(jobs, "submit", lambda name, fn, **kw: captured.append((name, fn)) or "mock")
    monkeypatch.setattr(disclosure, "fetch", lambda *a: ([notice()], "巨潮"))
    monkeypatch.setattr(
        intel_facts, "fetch", lambda s: dict(lines=["现金流"], industry="餐饮", warnings=[], missing=[])
    )
    assert account.post("/intel/refresh", data={"symbol": S}).status_code == 200
    assert len(captured) == 1
    captured[0][1]()
    assert "现金流" in account.get("/intel?symbol=" + S).text
    assert intel.tick() == 1 and intel.tick() == 0
    assert len(captured) == 1
    assert "重大合同" in account.get("/intel").text


def test_invalid_codes_and_cross_origin(account):
    assert account.get("/intel?symbol=999999").status_code == 422
    assert account.post("/intel/refresh", data={"symbol": "123456"}).status_code == 422
    assert (
        account.post(
            "/intel/plan", data={"symbol": S, "floor": "nan", "thesis": "a", "invalid_if": "a"}
        ).status_code
        == 422
    )
    assert (
        account.post("/intel/auto", headers={"origin": "https://other.invalid"}, data={"daily": 1}).status_code
        == 403
    )
    assert (
        account.post(
            "/intel/subscribe", data=dict(scope="custom", symbols=S, cooldown=30, cap=2, stages=["invalid"])
        ).status_code
        == 200
    )
    assert intel.policy()["symbols"] == [S]
    assert intel.policy()["stages"] == ["invalid"]


def test_temporal_indicators_and_frozen(account):
    data = dict(
        symbol=S, day="2026-12-14", label="同店客流", amount=260, unit="人", source="https://example.org/report"
    )
    assert account.post("/intel/driver", data=data).status_code == 200
    assert account.post("/intel/driver", data=dict(data, source="javascript:alert(1)")).status_code == 422
    assert account.post("/intel/driver", data=dict(data, day="2026-12-16")).status_code == 422
    assert "同店客流" in "".join(intel.context(S))
    assert not intel.indicators(S, "2026-12-15 09:00:00")
    n = notice()
    intel.record(S, [n], "巨潮", NOW)
    intel.ingest([event()], portfolio.watchlist(), intel.policy(), TIME)
    intel.record(S, [dict(n, details={"period": "新增期限"})], "巨潮", "2026-12-15 11:00:00")
    text = account.get("/intel").text
    assert "同店客流" in text and "重大合同" in text and "新增期限" not in text


def test_account_isolation(account, monkeypatch, tmp_path):
    from stock_monitor.config import get_settings

    intel.record(S, [notice()], "巨潮", NOW)
    intel.configure({"daily": 1})
    assert len(intel.versions()) == 1 and intel.policy()["paid_at"]
    with monkeypatch.context() as mp:
        mp.setenv("DB_PATH", str(tmp_path / "other.db"))
        mp.setenv("SHARED_MODE", "true")
        get_settings.cache_clear()
        db.init_db()
        assert not intel.policy()["daily"]
        assert not portfolio.watchlist()
        assert not intel.timeline() and not intel.versions() and not intel.coverage()
        assert "重大合同" not in account.get("/intel?symbol=" + S).text
    get_settings.cache_clear()
    assert intel.policy()["daily"] == 1


def test_etf_matched_days(monkeypatch):
    dates = [f"2026-09-0{i}" for i in range(1, 7)]
    monkeypatch.setattr(
        intel_facts,
        "_closes",
        lambda code, cutoff: {day: 10 + (i if code == "512480" else 0) for i, day in enumerate(dates)},
    )
    monkeypatch.setattr(intel_facts, "_scale", lambda day: {"512480": 100 if day == dates[0] else 80})
    lines, missing = intel_facts.etf("半导体")
    assert not missing and "50.00" in lines[0] and "-20.00" in lines[1]
    monkeypatch.setattr(intel_facts, "_scale", lambda day: {})
    assert intel_facts.etf("半导体")[1] == ["ETF 份额"]


def test_no_body_no_financial_claim(monkeypatch):
    row = dict(notice(), day=datetime.now(disclosure.CN).date().isoformat(), published="")
    monkeypatch.setattr(disclosure, "east", lambda *a: [row])
    monkeypatch.setattr(disclosure, "official", lambda *a: [dict(row, url="https://static.cninfo.com.cn/a")])
    result, names = disclosure.fetch(S)
    assert names == "东财、巨潮"
    assert len(result) == 1 and not result[0].get("details")
    with pytest.raises(ValueError):
        disclosure.fetch("999999")


def test_revocation_and_failure_budget(account, monkeypatch):
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "fake"})
    account.post("/intel/auto", data={"daily": 1, "consent": "authorize"})
    monkeypatch.setattr(intel, "now_cn", lambda: TIME + timedelta(minutes=2))
    calls = []

    def failed(symbol, **kw):
        calls.append(symbol)
        raise RuntimeError("离线验证")

    monkeypatch.setattr(analyzer, "analyze", failed)
    candidate, live = prepare_paid(monkeypatch)
    with pytest.raises(RuntimeError):
        intel._auto(candidate)
    intel._auto(candidate)
    assert len(calls) == 1 and "失败或中断" in account.get("/intel").text
    account.post("/intel/auto", data={"daily": 0})
    intel._auto(candidate)
    assert len(calls) == 1


def test_notice_date_and_prioritization(account, monkeypatch):
    row = notice()
    row.update(
        kind="解禁", risk=True, details=disclosure.excerpts("上市流通日期：2026年12月16日，数量按文件办理。")
    )
    intel.record(S, [row], "巨潮", NOW)
    monkeypatch.setattr(jobs, "submit", lambda *a, **kw: None)
    assert intel.tick() == 2
    assert intel.tick() == 0
    assert "待复核的持仓风险" in account.get("/intel").text
    assert "公告日期临近" in account.get("/intel").text
    assert account.get("/intel/status").json()["latest"] == 2


def test_only_verified_times(account, monkeypatch):
    row = dict(notice(), published="")
    intel.record(S, [row], "巨潮", NOW)
    assert intel.evidence(S)["counts"] == {1: None, 3: None, 7: None}
    assert "补充得较晚" in intel.explain(event(asof="2026-12-15 10:00:00"), intel.evidence(S), {})
    daily = dict(
        day=NOW[:10],
        events=[event()],
        state="ready",
        quotes={S: {"industry": "餐饮"}},
        sectors=[dict(industry="餐饮", n=15, up=10, state="扩散", median=1.5)],
    )
    monkeypatch.setattr(intel, "snapshots", lambda: (daily, {}))
    html = account.get("/intel?symbol=" + S).text
    assert "扩散" in html and "合同与订单" in html and "近24 小时" in html


def prepare_paid(monkeypatch):
    when = intel.now_cn()
    stamp = portfolio.stamp(when)
    candidate = event(
        stage="confirmed",
        asof=stamp,
        episode="a",
        event_id="a:confirmed",
        expires_at=portfolio.stamp(when + timedelta(minutes=3)),
    )
    accepted = intel.ingest([candidate], portfolio.watchlist(), intel.policy(), when)[0]
    with db.get_db() as conn:
        conn.execute("INSERT INTO intel_queue(symbol,requested,last_ok) VALUES(?,?,?)", (S, stamp, stamp))
    live = dict(
        state="ready",
        day=stamp[:10],
        industry_day=stamp[:10],
        asof=stamp,
        source="本地",
        events=[candidate],
        market={S: dict(price=10, quote_time=when.timestamp(), source="本地", industry="餐饮")},
    )
    monkeypatch.setattr(intel, "snapshots", lambda: ({}, live))
    return accepted, live


@pytest.mark.parametrize("change", ["off", "expired", "stale", "dropped", "sold", "source", "withdraw"])
def test_reverify_when_model_runs(account, monkeypatch, change):
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "fake"})
    calls = []
    queued = []
    monkeypatch.setattr(jobs, "submit", lambda name, fn, **kw: queued.append(fn) or "id")
    monkeypatch.setattr(analyzer, "analyze", lambda *a, **kw: calls.append(a) or {"id": 1})
    intel.configure({"stages": ["confirmed"], "daily": 1})
    when = TIME + timedelta(minutes=1)
    monkeypatch.setattr(intel, "now_cn", lambda: when)
    candidate, live = prepare_paid(monkeypatch)
    intel._pending(when, intel.policy(), {}, live)
    assert len(queued) == 1
    if change == "off":
        intel.configure({"scope": "off"})
        assert not intel.policy()["daily"]
    if change == "withdraw":
        intel.configure({"daily": 0})
    if change == "expired":
        live["events"][0]["expires_at"] = portfolio.stamp(when)
    if change == "stale":
        live["market"][S]["quote_time"] -= 180
    if change == "dropped":
        live["events"].clear()
    if change == "sold":
        with db.get_db() as conn:
            conn.execute("UPDATE watchlist SET quantity=NULL")
    if change == "source":
        live["source"] = "其他"
    queued[0]()
    assert not calls
    with db.get_db() as conn:
        assert not conn.execute("SELECT * FROM intel_runs").fetchall()


def test_muted_subscription_never_enables_paid_notices(account, monkeypatch):
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "fake"})
    intel.configure({"daily": 1})
    intel.configure({"scope": "off"})
    when = TIME + timedelta(minutes=1)
    monkeypatch.setattr(intel, "now_cn", lambda: when)
    assert account.post("/intel/auto", data=dict(daily=1, consent="authorize")).status_code == 422
    risk = event(stage="notice", risk=True)
    retained = intel.ingest([risk], portfolio.watchlist(), intel.policy(), when)
    assert retained and not intel._eligible(retained[0], intel.policy(), portfolio.watchlist(), when)


def test_queue_bound_recovery_and_feedback(account, monkeypatch):
    submitted = []
    monkeypatch.setattr(jobs, "submit", lambda name, fn, **kwargs: submitted.append(fn) or "task")
    for i in range(3):
        assert intel.schedule({f"60000{i}": 9}, manual=True) == 1
    assert intel.schedule({"600003": 1, "600004": 1}) == 1
    assert len(submitted) == 4
    assert "4 个核对任务" in account.post("/intel/refresh", data=dict(symbol=S)).text
    assert "正在核对或排队" in account.post("/intel/refresh", data=dict(symbol="600000")).text

    def crash(*args):
        raise RuntimeError("模拟中断")

    monkeypatch.setattr(intel, "_refresh", crash)
    with pytest.raises(RuntimeError):
        submitted[0]()
    monkeypatch.setattr(jobs, "submit", lambda *args, **kwargs: None)
    assert "未成功提交" in account.post("/intel/refresh", data=dict(symbol=S)).text
    monkeypatch.setattr(jobs, "submit", lambda *args, **kwargs: "task")
    assert intel.schedule({S: 9}, manual=True) == 1
    monkeypatch.setattr(intel, "now_cn", lambda: TIME + timedelta(minutes=9))
    assert intel.schedule({S: 9}, manual=True) == 1
    with db.get_db() as conn:
        assert conn.execute("SELECT count(*) FROM intel_queue WHERE status='核对中'").fetchone()[0] == 1


def test_rotation_risk_and_membership(account, monkeypatch):
    from stock_monitor import radar

    group = dict(industry="餐饮", risk=False, state="扩散", n=20, breadth=70)
    monkeypatch.setattr(radar, "live_rotation", lambda *args: dict(sectors=[group.copy()]))
    daily = dict(day="2026-12-14", state="ready", sectors=[group.copy()])
    watch = portfolio.watchlist()
    plans = {S: dict(thesis="需求提升", invalid_if="销售下降", result="", id=7, due="", floor=None)}

    def tick(offset, old=False):
        when = TIME + timedelta(minutes=offset)
        q = dict(quote_time=when.timestamp(), price=10, industry="餐饮", source="测试")
        live = dict(
            day=NOW[:10],
            industry_day=("2026-12-14" if old else NOW[:10]),
            market={S: q},
            state="ready",
            asof=portfolio.stamp(when),
            source="测试",
        )
        events = portfolio.check(watch, plans, daily, live, when)
        return intel.ingest(events, watch, intel.policy(), when)

    assert not tick(0)
    group.update(risk=True, state="头部集中", breadth=25)
    assert not tick(1, old=True)
    result = tick(2)
    assert len(result) == 1 and "扩散后转弱" in result[0]["label"]
    assert "需求提升" in result[0]["reason"] and "2026-12-14" in result[0]["reason"]
    assert not tick(3)


def test_auto_guard_before_http(account, monkeypatch):
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "fake"})
    intel.configure({"daily": 1})
    monkeypatch.setattr(intel, "now_cn", lambda: TIME + timedelta(minutes=1))
    event, live = prepare_paid(monkeypatch)
    checked = []

    def simulate_worker(symbol, *, intel_event, **kw):
        assert intel.can_continue(symbol, intel_event)
        live["events"].clear()
        with pytest.raises(analyzer.LLMError, match="自动研究授权"):
            analyzer._post_chat({"intel_event": (symbol, intel_event), "base_url": "https://example.invalid"}, {})
        checked.append(True)
        return {"id": 1}

    monkeypatch.setattr(analyzer, "analyze", simulate_worker)
    intel._auto(event)
    assert checked


@pytest.mark.parametrize("allowed_attempts", [0, 1, 2])
def test_auto_guard_rechecks_after_rate_limit(monkeypatch, allowed_attempts):
    event = (S, "a:confirmed")
    cfg = {
        "intel_event": event,
        "base_url": analyzer.GO_BASE,
        "model": analyzer.GO_MODEL,
        "api_key": "fake",
        "timeout": 1,
    }
    payload = {}
    order = []
    sessions = []

    def allowed(symbol, key):
        assert (symbol, key) == event
        order.append("check")
        return len(sessions) < allowed_attempts

    def limited(url, *, headers, json, timeout):
        order.append("post")
        sessions.append(headers["x-opencode-session"])
        return analyzer.httpx.Response(429, text="rate limited")

    monkeypatch.setattr(intel, "can_continue", allowed)
    monkeypatch.setattr(analyzer.httpx, "post", limited)
    monkeypatch.setattr(analyzer.ai_diagnostics, "before_request", lambda: order.append("count"))
    monkeypatch.setattr(analyzer.time, "sleep", lambda seconds: order.append("wait"))
    with pytest.raises(analyzer.LLMError, match="自动研究授权"):
        analyzer._post_chat(cfg, payload)
    assert order == ["check", "count", "post", "wait"] * allowed_attempts + ["check"]
    if allowed_attempts:
        assert sessions == [cfg["_go_session"]] * allowed_attempts
    else:
        assert "_go_session" not in cfg
        assert payload == {}


def test_today_close_or_disclosure_only(account):
    close = event(
        event_id=f"close:{NOW[:10]}:{S}", stage="confirmed", source="收盘日线", asof="2026-12-15 15:00:00"
    )
    daily = dict(events=[close], day=NOW[:10], state="ready")
    assert not intel._active(close, TIME, daily, {})
    assert intel._active(close, TIME.replace(hour=17), daily, {})
    assert not intel._active(close, TIME.replace(hour=17), dict(daily, state="stale"), {})
    n = notice()
    intel.record(S, [n], "巨潮", NOW)
    signal = event(event_id="notice:" + n["key"], stage="notice")
    assert intel._active(signal, TIME, {}, {})
    assert not intel._active(signal, TIME + timedelta(days=1), {}, {})


def episode(key, stage="watch", symbol=S, kind="fade", risk=True):
    return event(
        symbol,
        episode=key,
        stage=stage,
        kind=kind,
        risk=risk,
        event_id=key + ":" + stage,
        label="冲高回落",
        expires_at="2026-12-15 10:40:00",
    )


@pytest.mark.parametrize("end", ["expired", "invalid"])
def test_terminal_is_not_holding_risk(account, monkeypatch, end):
    watch = portfolio.watchlist()
    cfg = dict(intel.DEFAULT, stages=["confirmed"])
    start = episode("a")
    assert intel.ingest([start], watch, cfg, TIME)
    monkeypatch.setattr(
        intel, "snapshots", lambda: ({}, dict(day=NOW[:10], state="ready", events=[start], source="本地"))
    )
    assert "待复核的持仓风险" in account.get("/intel").text
    assert not intel.ingest([episode("a", end), episode("orphan", end)], watch, cfg, TIME)
    assert "待复核的持仓风险" not in account.get("/intel").text
    assert "仅归档" in account.get("/intel?view=ended").text
    with db.get_db() as conn:
        rows = conn.execute("SELECT * FROM intel_inbox WHERE stage=?", (end,)).fetchall()
        assert len(rows) == 1 and rows[0]["muted"] and not rows[0]["risk"]
        assert not db.loads(rows[0]["data"])["risk"]


def test_explicit_terminal_subscription_requires_delivery(account):
    cfg = dict(intel.DEFAULT, stages=["confirmed", "expired"])
    assert not intel.ingest([episode("a", risk=False)], portfolio.watchlist(), cfg, TIME)
    assert not intel.ingest([episode("a", "expired")], portfolio.watchlist(), cfg, TIME)
    assert intel.ingest([episode("b", "confirmed")], portfolio.watchlist(), cfg, TIME)
    sent = intel.ingest([episode("b", "expired")], portfolio.watchlist(), cfg, TIME)
    assert len(sent) == 1 and not sent[0]["risk"]
    assert not intel.ingest([episode("b", "expired")], portfolio.watchlist(), cfg, TIME)
    assert not intel.ingest([episode("b", "watch")], portfolio.watchlist(), cfg, TIME)


def test_source_change_risk_dedup_preserves_other_alerts(account):
    cfg = dict(intel.DEFAULT, scope="all", cap=1)
    watch = portfolio.watchlist()
    assert len(intel.ingest([episode("1")], watch, cfg, TIME)) == 1
    changed = [episode("1", "expired"), dict(episode("2"), source="备源")]
    assert not intel.ingest(changed, watch, cfg, TIME + timedelta(minutes=1))
    assert not intel.ingest([episode("2", "expired"), episode("3")], watch, cfg, TIME + timedelta(minutes=2))
    assert "风险冷却合并" in account.get("/intel?view=merged").text
    other = [episode("3", "confirmed"), episode("4", symbol="600519"), episode("5", kind="heavy_amount")]
    assert len(intel.ingest(other, watch, cfg, TIME + timedelta(minutes=2))) == 3
    independent = [
        event(kind=k, stage=st, risk=True, event_id=str(i))
        for i, (k, st) in enumerate(
            [
                ("plan_live", "invalid"),
                ("plan_close", "invalid"),
                ("disclosure", "notice"),
                ("disclosure", "notice"),
            ]
        )
    ]
    assert len(intel.ingest(independent, watch, cfg, TIME + timedelta(minutes=2))) == 4
    assert intel.ingest([episode("6")], watch, cfg, TIME + timedelta(minutes=6))


def test_priority_live_expiry_and_legacy_terminal(account, monkeypatch):
    start = episode("a", "confirmed")
    intel.ingest([start], portfolio.watchlist(), intel.DEFAULT, TIME)
    assert "待复核的持仓风险" not in account.get("/intel").text
    live = dict(day=NOW[:10], state="ready", events=[dict(start, expires_at=NOW)], source="本地")
    monkeypatch.setattr(intel, "snapshots", lambda: ({}, live))
    assert "待复核的持仓风险" not in account.get("/intel").text
    live["events"] = [start]
    assert "待复核的持仓风险" in account.get("/intel").text
    intel.ingest([episode("a", "expired")], portfolio.watchlist(), intel.DEFAULT, TIME)
    with db.get_db() as conn:
        conn.execute("UPDATE intel_inbox SET risk=1,muted='' WHERE stage='expired'")
    assert "待复核的持仓风险" not in account.get("/intel").text
    assert "过期 · 冲高回落" not in account.get("/intel?view=risk").text
    assert "过期 · 冲高回落" in account.get("/intel?view=ended").text


def test_230_repeated_source_changes(account):
    cfg = dict(intel.DEFAULT, scope="all", stages=["watch", "confirmed"])
    watch = portfolio.watchlist()
    symbols = [f"60{i:04d}" for i in range(230)]
    active = [episode(s + ":0", symbol=s) for s in symbols]
    assert len(intel.ingest(active, watch, cfg, TIME)) == 230
    for i, source in enumerate(("备源", "本地"), 1):
        expired = [dict(e, stage="expired", event_id=e["episode"] + ":expired") for e in active]
        active = [dict(episode(s + ":" + str(i), symbol=s), source=source) for s in symbols]
        assert not intel.ingest(expired + active, watch, cfg, TIME + timedelta(minutes=i))
    with db.get_db() as conn:
        assert conn.execute("SELECT count(*) FROM intel_inbox WHERE muted=''").fetchone()[0] == 230
        assert (
            conn.execute("SELECT count(*) FROM intel_inbox WHERE risk=0 AND stage='expired'").fetchone()[0] == 460
        )
        assert conn.execute("SELECT count(*) FROM intel_inbox WHERE muted='风险冷却合并'").fetchone()[0] == 460


def test_active_merged_risk_shares_original_unread(account, monkeypatch):
    watch = portfolio.watchlist()
    intel.ingest([episode("a")], watch, intel.DEFAULT, TIME)
    changed = dict(episode("b"), source="备用", reason="新报价依据")
    assert not intel.ingest([episode("a", "expired"), changed], watch, intel.DEFAULT, TIME)
    live = dict(day=NOW[:10], state="ready", events=[changed], source="备用")
    monkeypatch.setattr(intel, "snapshots", lambda: ({}, live))
    text = account.get("/intel").text
    assert "新报价依据" in text and "1 条未读" in text
    account.post("/intel/review", data=dict(target="event", id=1, result="已读"))
    assert "待复核的持仓风险" not in account.get("/intel").text
