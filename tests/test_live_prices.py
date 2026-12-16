"""实时分析使用的报价时间、日历与主备切换。只用合成快照和可控时钟。"""
import threading
from datetime import datetime

import pytest

from stock_monitor import analyzer, trading_days
from stock_monitor.datasource import em, kline, local, stock

SYMBOL = "600519"
DAYS = ("2026-12-09", "2026-12-10", "2026-12-11")


def instant(when):
    return datetime.fromisoformat(when).replace(tzinfo=local.CN)


def quote(when="2026-12-11 09:59:59", **overrides):
    return {"code": SYMBOL, "price": 20.5, "quote_time": instant(when).timestamp(), **overrides}


def snapshot(spot=None, indicators=None, **props):
    return {"stock": {"symbol": SYMBOL, "spot": spot, "indicators": indicators, **props}}


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    def set_clock(when):
        fixed = instant(when)

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed

        monkeypatch.setattr(analyzer, "datetime", Clock)
        monkeypatch.setattr(stock, "_now", lambda: fixed)

    set_clock("2026-12-11 10:00:00")
    monkeypatch.setattr(trading_days, "trade_dates", lambda: DAYS)
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a: pytest.fail("不应调用模型"))
    return set_clock


@pytest.mark.parametrize("bad", [
    quote("2026-12-10 15:00:00"), quote("2026-12-11 09:54:59"), quote("2026-12-11 10:00:01"),
    quote(quote_time=None), quote(quote_time=0), quote(quote_time=float("nan")),
    quote(code="600000"), quote(date="2026-12-10"), quote(price=float("inf")),
    quote(stale=True), quote(halted=True), quote(volume=0),
])
def test_invalid_spot_cannot_become_a_decision(bad):
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snapshot(bad, {"date": DAYS[-2], "price": 18}))


def test_halted_context_blocks_even_if_quote_is_fresh():
    with pytest.raises(analyzer.LLMError, match="停牌"):
        analyzer.analyze_snapshot(snapshot(quote(), halted=True))


@pytest.mark.parametrize("when, price_time, basis", [
    ("2026-12-11 10:00:00", "2026-12-11 09:55:00", "盘中报价"),
    ("2026-12-11 12:15:00", "2026-12-11 11:30:00", "午间休市报价"),
    ("2026-12-11 15:20:00", "2026-12-11 15:00:00", "收盘报价"),
    ("2026-12-12 10:00:00", "2026-12-11 15:00:00", "收盘报价"),
    ("2026-12-14 08:55:00", "2026-12-11 15:00:00", "收盘报价"),
])
def test_valid_time_windows_preserve_source_time(clock, when, price_time, basis):
    clock(when)
    original = snapshot(quote(price_time))
    spot = analyzer._live_snapshot(original)["stock"]["spot"]
    assert spot["price_basis"] == basis and spot["quote_time"] == instant(price_time).timestamp()
    assert "price_basis" not in original["stock"]["spot"]


@pytest.mark.parametrize("when, price_time", [
    ("2026-12-11 12:00:00", "2026-12-11 10:10:00"),
    ("2026-12-11 13:00:01", "2026-12-11 11:30:00"),
    ("2026-12-11 15:20:00", "2026-12-11 14:59:59"),
    ("2026-12-12 10:00:00", "2026-12-10 15:00:00"),
    ("2026-12-14 09:25:00", "2026-12-14 09:24:59"),
])
def test_earlier_session_not_relabelled_as_current(clock, when, price_time):
    clock(when)
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snapshot(quote(price_time)))


def test_unknown_weekday_not_assumed_closed(clock, monkeypatch):
    clock("2026-12-14 10:00")
    prior = snapshot(quote("2026-12-11 15:00"))
    with pytest.raises(analyzer.LLMError, match="交易日"):
        analyzer.analyze_snapshot(prior)
    monkeypatch.setattr(trading_days, "is_trade_date", lambda day: False)
    assert analyzer._live_snapshot(prior)["stock"]["spot"]["price_basis"] == "收盘报价"


def test_incomplete_calendar_cannot_authorize_old_close(clock, monkeypatch):
    clock("2026-12-12 11:00")
    monkeypatch.setattr(trading_days, "trade_dates", lambda: DAYS[:-1])
    with pytest.raises(analyzer.LLMError, match="交易日"):
        analyzer.analyze_snapshot(snapshot(quote("2026-12-10 15:00")))


@pytest.mark.parametrize("ind", [
    {"price": 21}, {"price": 21, "date": DAYS[-2]}, {"price": 21, "date": "2026-12-14"},
    {"price": 21, "date": DAYS[-1], "stale": True},
    {"price": 21, "date": DAYS[-1], "quote_time": instant("2026-12-14 15:00").timestamp()},
])
def test_indicator_price_must_be_verified_close(clock, ind):
    clock("2026-12-12 10:00")
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snapshot(indicators=ind))


def test_indicator_only_is_not_intraday_price(clock):
    yesterday = {"date": DAYS[-2], "price": 21}
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snapshot(indicators=yesterday))
    assert analyzer._live_snapshot(snapshot(quote(), yesterday))["stock"]["indicators"] == yesterday
    today = {"date": DAYS[-1], "price": 23}
    assert analyzer._live_snapshot(snapshot(quote(), today))["stock"]["indicators"] is None
    clock("2026-12-11 15:20")
    with pytest.raises(analyzer.LLMError):
        analyzer.analyze_snapshot(snapshot(indicators=today))
    clock("2026-12-11 16:00")
    assert analyzer._live_snapshot(snapshot(indicators=today))["stock"]["indicators"] == today


@pytest.mark.parametrize("bad", [
    quote(quote_time=None), quote("2026-12-11 09:00"), quote("2026-12-10 15:00"),
    quote("2026-12-11 10:00:01"), quote(code="000001"), quote(price=0),
])
def test_bad_primary_switches_to_valid_backup(monkeypatch, bad):
    monkeypatch.setattr(em, "stock_spot", lambda s: bad)
    monkeypatch.setattr(kline, "fetch_spot", lambda s: quote(price=22))
    row = stock.fetch_spot(SYMBOL)
    assert row["source"] == "腾讯" and row["price"] == 22


def test_good_primary_does_not_request_backup(monkeypatch):
    monkeypatch.setattr(em, "stock_spot", lambda s: quote())
    monkeypatch.setattr(kline, "fetch_spot", lambda s: pytest.fail("有效行情不再补查"))
    assert stock.fetch_spot(SYMBOL)["source"] == "东财"


def test_bad_secondary_not_published(monkeypatch):
    monkeypatch.setattr(em, "stock_spot", lambda s: quote(quote_time=None))
    monkeypatch.setattr(kline, "fetch_spot", lambda s: quote("2026-12-10 15:00"))
    with pytest.raises(ValueError, match="可核验"):
        stock.fetch_spot(SYMBOL)


def test_slow_primary_does_not_hold_ready_secondary(monkeypatch):
    release, finished = threading.Event(), threading.Event()

    def slow(symbol):
        release.wait(2)
        finished.set()
        return quote(price=5)

    monkeypatch.setattr(em, "stock_spot", slow)
    monkeypatch.setattr(kline, "fetch_spot", lambda s: quote(price=19))
    try:
        assert stock.fetch_spot(SYMBOL)["price"] == 19
        assert not finished.is_set()
    finally:
        release.set()
        assert finished.wait(1)
