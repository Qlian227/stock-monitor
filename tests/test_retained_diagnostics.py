"""核对诊断与不同口径的留存金额。测试不访问个人库、行情源或外部模型。"""

from fastapi.testclient import TestClient
from stock_monitor import ai_quality, db, jobs
from stock_monitor.main import app

DAY = "2026-12-15"
REASON = "证据校验失败，summary 的报价、均线数值或高低关系与行情不符"


def test_fact_errors_with_private_payload(tmp_db):
    raw = [
        {
            "field": "summary",
            "category": "relation",
            "key": "price",
            "actual": 22.0,
            "relation": "lt",
            "other_key": "ma20",
            "other_actual": 21.18,
            "private": "unsafe-text",
        },
        {"field": "reasons", "category": "value", "key": "ma20", "actual": 21.18, "claimed": 20.31},
        {"field": "summary", "category": "unsafe-text", "key": "ma5", "actual": 202},
    ]
    key = ai_quality.record(
        "002472",
        model="offline",
        strategy_version="v1",
        status="failed",
        reason=REASON,
        diagnostics={"stage": "validate", "fact_details": raw},
    )
    stats = ai_quality.stats()
    assert stats["evidence_errors"] == 1 and stats["format_errors"] == 0
    assert len(stats["top_reasons"]) == 2
    with db.get_db() as conn:
        saved = conn.execute("SELECT diagnostics FROM ai_quality").fetchone()[0]
        assert "unsafe-text" not in saved
    html = TestClient(app).get("/ai/quality/" + key).text
    assert "20日均线" in html and "21.18" in html and "20.31" in html
    assert "低于" in html and "summary 的报价" not in html
    assert "均线" in jobs.classify_error(REASON)


def test_legacy_price_error_no_invention(tmp_db):
    key = ai_quality.record("002472", model="offline", strategy_version="v1", status="failed", reason=REASON)
    page = TestClient(app).get("/ai/quality/" + key).text
    assert "综合结论" in page and "原句" in page and "summary 的报价" not in page
    assert ai_quality.stats()["evidence_errors"] == 1


def test_legacy_flow_scope(tmp_db):
    stock = {
        "symbol": "600410",
        "evidence_day": DAY,
        "board_today": {"date": DAY, "name": "IT服务Ⅱ", "source": "东财板块行情", "main_net": -3535880960},
        "extra_evidence": ["2026-09-30 累计经营现金净额 -5.855亿", "2027-03-31 累计经营现金净额 89.931亿"],
    }
    pulse = {
        "board_flow": {
            "date": DAY,
            "total": -182.50,
            "source": "东财行业行情",
            "top": [{"name": "半导体", "main_net": 43.25}],
        }
    }
    issue = {
        "field": "summary",
        "code": "missing",
        "claim": "主力当日净流出",
        "reported_amount": -18250000000,
    }
    issue2 = {
        "field": "counterevidence",
        "code": "amount",
        "claim": "主力当日净流入",
        "reported_amount": 4325000000,
    }
    audit = {
        "quality": "partial",
        "flow_details": [issue, issue2],
        "flow_issues": ["summary"],
        "anchors": {},
        "outlook": {},
    }
    with db.get_db() as conn:
        conn.execute(
            "INSERT INTO analyses(id,symbol,decision,strategy_version,created_at,snapshot) VALUES(363,'600410','pending','v1',?,?)",
            (db.now(), db.dumps({"stock": stock, "pulse": pulse, "audit": audit})),
        )
    key = ai_quality.record(
        "600410", model="offline", strategy_version="v1", status="partial", analysis_id=363
    )
    c = TestClient(app)
    for url in ("/analysis/363", "/ai/quality/" + key):
        page = c.get(url).text.split('id="fund-evidence"')[1].split("</section>")[0]
        assert "原句" in page and "累计经营现金净额" in page and "-5.855" in page and "89.931" not in page
        assert "-182.50" in page and "-35.36" in page and "口径" in page and "原快照缺少" in page
        assert "43.25" in page and "半导体" in page
        assert "金额接近" in page


def test_private_retains_checked_catalog_and_revalidation(tmp_db):
    import pytest
    from stock_monitor import ai_contract, analyzer

    from tests.ai_reply import reply

    db.set_setting("llm_api_key", "offline-test")
    db.set_setting("llm_model", "offline")
    cfg = analyzer.llm_config()
    values = {"price": 1290.88, "ma20": 1305.17}
    stock = {
        "symbol": "000678",
        "evidence_day": DAY,
        "indicators": {"date": DAY},
        "board_today": {"date": DAY, "name": "半导体", "source": "东财板块行情", "main_net": 4325000000},
    }
    with pytest.raises(analyzer.LLMError) as exc:
        ai_contract.checked(
            reply(confidence="65%", summary="[fact:price] 低于 [fact:ma20]"),
            {"stock": stock},
            values,
            [],
            "v1",
            cfg,
            asof=DAY,
            quote_time=DAY + " 15:00:00",
            prompt_hash=analyzer.prompt_hash("v1"),
        )
    draft = exc.value.draft
    assert draft and draft["decision"]["fact_refs"]
    draft["context"]["fact_catalog"]["ma20"]["label"] = "unsafe-text"
    draft["context"]["flow_sources"]["industry_net"]["subject"] = "unsafe-text"
    key = ai_quality.record("000678", model="offline", strategy_version="v1", status="draft", draft=draft)
    assert "fact_catalog" not in str(ai_quality.detail(key))
    with db.get_db() as conn:
        item = db.loads(conn.execute("SELECT draft FROM ai_quality WHERE key=?", (key,)).fetchone()[0])
    assert "unsafe-text" not in str(item)
    assert item["context"]["flow_sources"]["industry_net"]["value"] == 4325000000
    assert item["context"]["fact_catalog"]["ma20"]["value"] == 1305.17
    assert ai_contract.revalidate(item, {"confidence": 0.64}) == {"confidence": 0.64}


def test_verified_page_rebuilds_only_known_references(tmp_db):
    audit = {
        "quality": "verified",
        "anchors": {"price": 22.0},
        "outlook": {},
        "fact_refs": [
            {"field": "summary", "id": "price", "text": "unsafe-text"},
            {"field": "summary", "id": "secret-id", "text": "unsafe-text"},
        ],
    }
    stock = {"symbol": "600410", "evidence_day": DAY}
    with db.get_db() as conn:
        conn.execute(
            "INSERT INTO analyses(id,symbol,decision,strategy_version,created_at,snapshot,price_at_decision) VALUES(372,'600410','hold','v1',?,?,22.0)",
            (db.now(), db.dumps({"stock": stock, "audit": audit})),
        )
    html = TestClient(app).get("/analysis/372").text
    assert "本次引用的已核对事实" in html and "现价22" in html and "unsafe-text" not in html


def test_legacy_comparisons_by_scope(tmp_db):
    from stock_monitor.web import diagnostic

    def compare(stock, detail, pulse=None):
        snap = {
            "stock": {"evidence_day": DAY, **stock},
            "pulse": pulse,
            "audit": {"quality": "partial", "flow_details": [detail]},
        }
        return diagnostic.view({"snapshot": snap, "decision": "pending"}, None)["amounts"]

    cash = {"extra_evidence": ["2026-09-30 累计经营现金净额 -5.855亿"]}
    issue = {
        "field": "reasons",
        "claim": "主力累计净额",
        "code": "calendar",
        "days": 1,
        "end_date": "2026-09-30",
        "reported_amount": -585500000,
    }
    row = compare(cash, issue)[0]
    assert row["matches"] == "依据" and row["amount"] == "-5.855 亿元"
    assert not compare(cash, {**issue, "end_date": "2026-06-30"})[0]["matches"]

    board = {
        "board_today": {"name": "IT服务Ⅱ", "main_net": -3535880960, "date": DAY, "source": "东财板块行情"}
    }
    issue = {
        "field": "summary",
        "claim": "主力当日净流出",
        "code": "missing",
        "days": 1,
        "end_date": DAY,
        "reported_amount": -3536000000,
    }
    row = compare(board, issue)[0]
    assert row["matches"] == "综合结论" and row["amount"] == "-35.36 亿元"
    assert not compare(board, {**issue, "reported_amount": 3536000000})[0]["matches"]

    pulse = {"board_flow": {"date": DAY, "source": "东财行业行情", "total": -182.50}}
    issue = {
        "field": "reasons",
        "claim": "其他主体累计净流出",
        "code": "subject",
        "end_date": DAY,
        "reported_amount": -18250000000,
    }
    row = compare({}, issue, pulse)[0]
    assert row["matches"] == "依据" and row["amount"] == "-182.50 亿元"


def test_unrelated_tool_and_market_amounts_never_labeled_industry(tmp_db):
    from stock_monitor import ai_quality, flow_sources
    from stock_monitor.web import diagnostic

    rows = [
        {"kind": "operating", "day": "2026-09-30", "value": -590000000, "precision": 10000000},
        {"kind": "lhb", "day": DAY, "value": 123000000, "precision": 1000000},
    ]
    stock = {"symbol": "600410", "evidence_day": DAY, "tool_flows": rows}
    snap = {"stock": stock, "pulse": {"southbound": {"date": DAY, "net_buy": -11.3}}}
    sources = flow_sources.with_sources(snap)
    context = {"flow_sources": sources["flow_sources"]}
    assert set(context["flow_sources"]) == {"southbound", "operating_20260930", "lhb_20261215"}
    from tests.test_ai_quality import draft

    db.set_setting("llm_api_key", "offline-test")
    db.set_setting("llm_model", "offline")
    raw = draft()
    raw["context"].update(context)
    saved = ai_quality._private(raw, "000678", "offline", "v1")
    assert saved["context"]["flow_sources"] == context["flow_sources"]
    amounts = diagnostic._amounts({"stock": sources}, [])
    assert len(amounts) == 3 and all("行业" not in r["source"] for r in amounts)
    assert {r["amount"] for r in amounts} == {"-5.9 亿元", "+1.23 亿元", "-11.30 亿元"}


def test_tool_rows_reconstructed_from_fixed_format_only(tmp_db):
    from stock_monitor.web import diagnostic

    financial = {
        "name": "get_fundamental_snapshot",
        "ok": True,
        "args": {},
        "result": "【600410 财务摘要 · AKShare】（报告期降序，金额折亿，同比为累计口径）\n经营现金流（新→旧 20260930）：-5.9亿",
    }
    lhb = {
        "name": "get_lhb_info",
        "ok": True,
        "args": {},
        "result": "【600410 东财近10日龙虎榜 2026-12-10 至 2026-12-15】共 1 次上榜：2026-12-11 净买额+1.23亿（样例）",
    }
    stock = {"symbol": "600410", "evidence_day": DAY}
    rows = diagnostic._amounts({"stock": stock, "tool_calls": [financial, lhb]}, [])
    assert {r["amount"] for r in rows} == {"-5.9 亿元", "+1.23 亿元"}
    stock["symbol"] = "600411"
    assert not diagnostic._amounts({"stock": stock, "tool_calls": [financial, lhb]}, [])
