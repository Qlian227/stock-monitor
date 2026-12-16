import pytest

from stock_monitor import analyzer
from stock_monitor.db import get_db
from tests.ai_reply import plan_reply as reply
from tests.test_analyzer import fake_live_snapshot


def run(monkeypatch, snap, text, version="v1"):
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"model": "offline", "api_key": "never-store"})
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **k: (text, []))
    return analyzer.analyze_snapshot(snap, version)


def test_audit_and_no_phantom_position(monkeypatch):
    snap = fake_live_snapshot(monkeypatch)
    with pytest.raises(analyzer.LLMError, match="非买入"):
        run(monkeypatch, snap, reply(suggested_position=1, holding_period="mid"))
    record = run(monkeypatch, snap, reply())
    assert record["suggested_position"] is record["holding_period"] is None
    assert record["invalidation"] == "收盘价 ≤ 1250 元"
    audit = record["snapshot"]["audit"]
    assert audit["model"] == "offline" and audit["quality"] == "verified"
    assert audit["prompt_hash"] == analyzer.prompt_hash("v1")
    assert audit["asof"] == "2026-09-09" and audit["outlook"]["5"] == "down"
    assert "never-store" not in str(record)


@pytest.mark.parametrize(
    "fields",
    [
        {"entry": None, "entry_trigger": "站上 MA20"},
        {"entry": {"kind": "close_above", "price": True, "valid_days": 1}},
        {"entry": {"kind": "close_above", "price": 1210, "valid_days": 1}},
        {"invalid_if": None},
        {"entry": {"kind": "close_above", "price": 1305, "valid_days": 21}},
        {"anchors": {"price": 1290.88, "ma20": 9999}},
        {"anchors": {"price": 1290.88}},
        {"counterevidence": " "},
        {"risks": []},
        {"outlook": {"1": "up"}},
        {"holder_action": "exit"},
        {"confidence": True},
        {"suggested_position": 1.0},
        {"suggested_position": None},
    ],
)
def test_reject_unverifiable_buys(monkeypatch, fields):
    snap = fake_live_snapshot(monkeypatch)
    snap["stock"]["holding"] = {"cost": 1300, "qty": 10}
    with pytest.raises(analyzer.LLMError):
        run(monkeypatch, snap, reply("buy", **{"holder_action": "hold", **fields}))


def test_insufficient_is_never_hold(monkeypatch):
    snap = fake_live_snapshot(monkeypatch)
    with pytest.raises(analyzer.LLMError, match="证据不足"):
        run(monkeypatch, snap, '{"decision":"insufficient","summary":"无法确认"}')
    snap["stock"] = {key: snap["stock"][key] for key in ("spot", "symbol")}
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **kw: pytest.fail("只有价格不能调用"))
    with pytest.raises(analyzer.LLMError, match="证据不足"):
        analyzer.analyze_snapshot(snap)


def test_flow_series_must_show_dates(monkeypatch):
    snap = fake_live_snapshot(monkeypatch)
    snap["stock"]["fund_flow"].insert(0, {"date": "2026-09-07", "main_net": 1e8})
    assert "2026-09-07" in analyzer.format_context(snap)
    with pytest.raises(analyzer.LLMError, match="方向不符"):
        run(monkeypatch, snap, reply(second="main_streak_2_neg"))


def test_change_must_be_explained_and_isolated(tmp_db, monkeypatch):
    snap = fake_live_snapshot(monkeypatch)
    with get_db() as db:
        for source, version in [("live", "v1"), ("backfill", "v1"), ("live", "bottom")]:
            db.execute(
                """INSERT INTO analyses(symbol,decision,strategy_version,created_at,source,price_at_decision)
                VALUES ('600519','avoid',?,'2026-09-09 10:13:10',?,1310)""",
                (version, source),
            )
    monkeypatch.setattr(analyzer, "full_snapshot", lambda symbol: snap)
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **k: (reply(), []))
    with pytest.raises(analyzer.LLMError, match="变化"):
        analyzer._prepare_analysis("600519", "v1", [])
    monkeypatch.setattr(
        analyzer,
        "chat_llm_agentic",
        lambda *a, **k: (reply(change_reason="报价回到短期支撑区间，风险收窄"), []),
    )
    with pytest.raises(analyzer.LLMError,match="change_reason"):
        analyzer._prepare_analysis("600519", "v1", [])
    monkeypatch.setattr(analyzer,"chat_llm_agentic",lambda *a,**k:(
        reply(change_reason=dict(previous="avoid", current="hold", basis="price_lt_ma20", why="C4")),[]))
    audit = analyzer._prepare_analysis("600519", "v1", [])["snapshot"]["audit"]
    assert audit["previous"]["id"] == 1 and audit["change_reason"]


@pytest.mark.parametrize(
    "fields",
    [
        {"reasons": ["现价9999", "MA20为9995"]},
        {"entry": {"kind": "close_above", "price": 1290.8, "valid_days": 2}},
        {"entry": {"kind": "close_below", "price": 1310, "valid_days": 2}},
    ],
)
def test_reject_unsupported_narrative_or_old_trigger(monkeypatch, fields):
    with pytest.raises(analyzer.LLMError):
        run(monkeypatch, fake_live_snapshot(monkeypatch), reply("buy", **fields))


@pytest.mark.parametrize("overrides", [{"code": "000001"}, {"price": 999.0}])
def test_historical_identity_and_close_disagreement(monkeypatch, overrides):
    snap = fake_live_snapshot(monkeypatch)
    snap["as_of"] = "2026-09-09"
    snap["stock"]["spot"].update(date=snap["as_of"], **overrides)
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: pytest.fail("行情不一致，不能调用模型"))
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snap)


def test_unknown_http_400_cannot_restart_model(monkeypatch):
    calls = []

    def reject(cfg, payload):
        calls.append(1)
        raise analyzer.LLMServiceError("接口返回 400: context too long")

    monkeypatch.setattr(analyzer, "_post_chat", reject)
    with pytest.raises(analyzer.LLMServiceError):
        analyzer.chat_llm_agentic(
            "s", "u", {}, {"model": "m", "base_url": "https://local.invalid", "api_key": "test"}
        )
    assert len(calls) == 1


def test_history_never_uses_cached_live_sector(monkeypatch):
    from stock_monitor import evidence

    params = []
    monkeypatch.setattr(evidence, "build", lambda sym, day, market: params.append(market) or {})
    snap = fake_live_snapshot(monkeypatch)
    snap["as_of"] = "2026-09-09"
    snap["stock"]["spot"].update(date=snap["as_of"])
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: reply())
    analyzer.analyze_snapshot(snap)
    assert params == [{}]  # None 会回落到实时缓存
