"""模型调用前后的证据边界与持仓一致性。测试只用本地替身。"""
from datetime import datetime

import pytest

from tests.ai_reply import plan_reply as reply

from stock_monitor import analyzer, trading_days
from tests.test_analyzer import fake_live_snapshot, fake_pulse, fake_snapshot


def test_partial_numbers_do_not_invent_evidence():
    snap = fake_snapshot()
    snap["stock"]["spot"].update(pct_change=None, open=None, high=None)
    snap["stock"]["indicators"].update(pct_change_1d=None, pct_change_5d=float("nan"), ma60=None)
    snap["stock"]["board_today"]["pct_change"] = None
    snap["stock"]["fund_flow"][0]["huge_net"] = None
    snap["market"]["china"][0]["pct_change"] = None
    snap["market"]["usdcny"]["pct_change"] = None
    snap["pulse"] = fake_pulse()
    snap["pulse"]["margin"]["rzye_chg_5d"] = None
    snap["pulse"]["southbound"]["net_buy"] = None
    snap["pulse"]["board_flow"]["total"] = None
    text = analyzer.format_context(snap)
    assert "1290.88" in text and "缺" in text
    assert "None" not in text and "nan" not in text


def test_calendar_failure_keeps_holding_and_quote_date(monkeypatch):
    snap = fake_snapshot()
    snap["stock"]["holding"] = {"cost": 1300, "qty": 200, "entry_date": "2026-09-01"}
    snap["stock"]["spot"]["quote_time"] = datetime.fromisoformat("2026-09-10T10:30:00+08:00").timestamp()
    calls = []
    def fail(start, day):
        calls.append((start, day))
        raise ValueError("日历缺失")
    monkeypatch.setattr(trading_days, "trade_days_between", fail)
    text = analyzer.format_context(snap)
    assert calls == [("2026-09-01", "2026-09-10")]
    assert "成本 1300 元" in text and "数量 200 股" in text and "浮动盈亏 -0.7%" in text
    assert "2026-09-10 10:30" in text and "已持有" not in text


def test_snapshot_with_only_close_distinguishes_quote_from_day_bar(monkeypatch):
    snap = fake_live_snapshot(monkeypatch)
    snap["stock"]["spot"] = None
    snap["stock"]["indicators"]["price"] = 1088.125
    def answer(system, user, snapshot, **kw):
        assert "实时行情缺失" in user and "1088.125" in user and "2026-09-09" in user
        return reply(confidence=0.4,invalid_if={"kind":"close_below","price":1060}), []
    monkeypatch.setattr(analyzer, "chat_llm_agentic", answer)
    assert analyzer.analyze_snapshot(snap)["price_at_decision"] == 1088.125


def test_historical_snapshot_strips_current_evidence(monkeypatch):
    snap = fake_snapshot()
    day = snap["as_of"] = snap["stock"]["indicators"]["date"]
    snap["stock"]["spot"].update(date=day, name="今日的改名")
    snap["stock"]["holding"] = {"cost": 1321, "qty": 200}
    snap["stock"]["extra_evidence"] = ["未来信号"]
    snap["pulse"] = fake_pulse()
    snap["market"]["china"][0]["date"] = "2026-09-11"
    def answer(system, user, **kw):
        assert day in system
        assert not any(term in user for term in ("今日的改名", "未来信号", "白酒板块回调", "3951.51", "1321"))
        return reply(confidence=0.5)
    monkeypatch.setattr(analyzer, "chat_llm", answer)
    record = analyzer.analyze_snapshot(snap)
    assert "holding" not in record["snapshot"]["stock"] and "今日的改名" not in str(record["snapshot"])
    assert "holding" in snap["stock"]  # 不修改调用方持有的原始资料。


def test_undated_or_future_data_is_not_a_historical_price(monkeypatch):
    snap = fake_snapshot()
    snap["as_of"] = "2026-05-07"
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **k: pytest.fail("未核验日期前不应请求模型"))
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snap)


@pytest.mark.parametrize("timestamp", ["2026-05-06T15:00:00+08:00", "2026-05-07T15:20:00+08:00"])
def test_mismatched_source_time_is_not_a_historical_price(monkeypatch, timestamp):
    snap = fake_snapshot()
    snap["as_of"] = "2026-05-07"
    snap["stock"]["spot"].update(date=snap["as_of"], quote_time=datetime.fromisoformat(timestamp).timestamp())
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **k: pytest.fail("决策日时间不符不应调用模型"))
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snap)


@pytest.mark.parametrize("has_position,decision,action,trigger,ok", [
    (True, "avoid", "", "", False),
    (True, "hold", "reduce", "", True),
    (False, "buy", "", " ", False),
    (False, "buy", "", "企稳后介入", False),
    (False, "buy", "", "站稳 1305 元", True),
    (False, "avoid", "exit", "站稳 1305 元", False),
])
def test_context_dependent_actions(monkeypatch, has_position, decision, action, trigger, ok):
    snap = fake_live_snapshot(monkeypatch)
    if has_position:
        snap["stock"]["holding"] = {"cost": 1300, "qty": 200}
    entry = {"kind":"close_above", "price":1305, "valid_days":4} if trigger == "站稳 1305 元" else None
    payload = reply(decision, holder_action=action, entry=entry)
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **kw: (payload, []))
    if not ok:
        with pytest.raises(analyzer.LLMError):
            analyzer.analyze_snapshot(snap)
        return
    record = analyzer.analyze_snapshot(snap)
    assert record["holder_action"] == (action if has_position else "")
    assert record["entry_trigger"] == ("后续 4 个交易日内，收盘价 ≥ 1305 元" if decision == "buy" else "")


@pytest.mark.parametrize("status,body,pauses", [
    (401, "authorization failed", []),
    (429, "余额不足", []),
    (429, "insufficient_quota", []),
    (429, "rate limited", [5, 10]),
    (503, "unknown charge state", []),
    (200, "invalid JSON", []),
    (200, '{"choices":[]}', []),
])
def test_provider_failure_limits_retries(monkeypatch, status, body, pauses):
    calls, sleeps = [], []

    def post(*args, **kwargs):
        calls.append(1)
        return analyzer.httpx.Response(status, text=body)

    monkeypatch.setattr(analyzer.httpx, "post", post)
    monkeypatch.setattr(analyzer.time, "sleep", sleeps.append)
    cfg = {"base_url": "https://example.invalid", "model": "fake", "api_key": "test", "timeout": 1}
    with pytest.raises(analyzer.LLMServiceError):
        analyzer.chat_llm("system", "user", cfg=cfg)
    assert sleeps == pauses and len(calls) == len(pauses) + 1
