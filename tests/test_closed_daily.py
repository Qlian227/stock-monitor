"""指标、图表和观察名单共用同一份截至最近收盘的个股样本。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json

import httpx
import pandas as pd
import pytest

from stock_monitor import bottom, cache
from stock_monitor.datasource import history, stock


DAYS = ("2026-12-09", "2026-12-10", "2026-12-11")
CODE = "600001"


class Clock(datetime):
    hour_of_day = 17

    @classmethod
    def now(cls, tz):
        return cls(2026, 12, 11, cls.hour_of_day, tzinfo=tz)


@pytest.fixture(autouse=True)
def folder(tmp_db, monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("不应触发外部查询")

    cache.invalidate()
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)
    monkeypatch.setattr(stock, "fetch_daily", blocked)
    monkeypatch.setattr(history, "datetime", Clock)
    monkeypatch.setattr(history, "_MIN_SYMBOLS", 1)
    (tmp_db.parent / "close-dates.json").write_text(json.dumps(DAYS))
    market = tmp_db.parent / "market-days"
    market.mkdir()
    yield market
    cache.invalidate()


def daily(folder, day, present=True):
    symbols = ["600002"] + ([CODE] if present else [])
    rows = ["symbol,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount"]
    rows += [f"{s}.SH,{day.replace('-', '')},10,11,9,10,10,0,0,100,100" for s in symbols]
    (folder / (day + ".csv")).write_text("\n".join(rows) + "\n")


def snapshot(day, price=10, code=CODE):
    cache.store("listings:market", 120, {"date": day, "rows": [{"f12": code, "f2": price}]})


def frame(days=DAYS, price=10):
    return pd.DataFrame({"date": list(days), "open": price, "high": price + 1,
                         "low": price - 1, "close": price, "volume": 100})


def test_price_checked_for_chart_and_bottom_even_with_local_history(folder):
    for day in DAYS:
        daily(folder, day)
    snapshot(DAYS[-1], price=10.005)
    assert stock.closed_daily("sh" + CODE).close.iloc[-1] == 10
    snapshot(DAYS[-1], price=10.01)
    with pytest.raises(history.HistoryUnavailable, match="不一致"):
        stock.closed_daily(CODE)
    with pytest.raises(history.HistoryUnavailable, match="不一致"):
        bottom.watch_add(CODE, "甲")


def test_missing_last_candle_never_replaced_by_pre_suspension_prices(folder):
    for day in DAYS:
        daily(folder, day, present=day != DAYS[-1])
    with pytest.raises(history.HistoryUnavailable, match="停牌|缺失"):
        stock.closed_daily(CODE, min_bars=2)


def test_short_listing_and_gap_return_actual_continuous_suffix(folder):
    for day in DAYS:
        daily(folder, day, present=day != DAYS[1])
    assert stock.closed_daily(CODE, min_bars=2).date.tolist() == [DAYS[-1]]
    assert stock.closed_daily(CODE).date.tolist() == [DAYS[-1]]


def test_missing_latest_file_requires_current_fallback_and_quote(folder, monkeypatch):
    for day in DAYS[:-1]:
        daily(folder, day)
    monkeypatch.setattr(stock, "fetch_daily", lambda code: frame(DAYS[:-1]))
    with pytest.raises(history.HistoryUnavailable, match="滞后"):
        stock.closed_daily(CODE)
    snapshot(DAYS[-1])
    monkeypatch.setattr(stock, "fetch_daily", lambda code: frame(price=9.99))
    with pytest.raises(history.HistoryUnavailable, match="不一致"):
        stock.closed_daily(CODE)
    monkeypatch.setattr(stock, "fetch_daily", lambda code: frame())
    assert stock.closed_daily(CODE).date.iloc[-1] == DAYS[-1]


def test_updated_snapshot_revalidates_cached_single_stock(folder, monkeypatch):
    snapshot(DAYS[-1])
    calls = []

    def live(code):
        calls.append(code)
        return frame()

    monkeypatch.setattr(stock, "fetch_daily", live)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(lambda _: len(stock.closed_daily(CODE)) == 3, range(4)))
    assert calls == [CODE]
    snapshot(DAYS[-1], price=11)
    with pytest.raises(history.HistoryUnavailable, match="不一致"):
        stock.closed_daily(CODE)


def test_older_quote_never_downgrades_fresher_local_market(folder):
    for day in DAYS:
        daily(folder, day)
    snapshot(DAYS[1], price=11)
    assert stock.closed_daily(CODE).date.tolist() == list(DAYS)


def test_intraday_single_stock_excludes_current_and_future_price(folder, monkeypatch):
    monkeypatch.setattr(Clock, "hour_of_day", 12)
    snapshot(DAYS[-1], price=15)
    monkeypatch.setattr(stock, "fetch_daily", lambda code: frame(DAYS + ("2026-12-14",)))
    assert stock.closed_daily(CODE).date.tolist() == list(DAYS[:-1])
    snapshot(DAYS[-1], price=10)
    monkeypatch.setattr(Clock, "hour_of_day", 16)
    assert stock.closed_daily(CODE).date.tolist() == list(DAYS)
    assert [k for k in cache._cache if k.startswith("closed:")] == ["closed:" + CODE]


def test_etf_outside_market_matrix_keeps_single_stock_history(folder, monkeypatch):
    for day in DAYS:
        daily(folder, day)
    snapshot(DAYS[-1])
    calls = []

    def live(code):
        calls.append(code)
        return frame()

    monkeypatch.setattr(stock, "fetch_daily", live)
    for code in ("510300", "sh510300"):
        assert stock.closed_daily(code).date.tolist() == list(DAYS)
    assert calls == ["510300"]


def test_halted_quote_and_zero_volume_are_not_closing_prices(folder, monkeypatch):
    snapshot(DAYS[-1], code="600002")
    with pytest.raises(history.HistoryUnavailable, match="停牌"):
        stock.closed_daily(CODE)

    snapshot(DAYS[-1])
    empty = frame()
    empty.loc[2, "volume"] = 0
    monkeypatch.setattr(stock, "fetch_daily", lambda code: empty)
    with pytest.raises(history.HistoryUnavailable, match="停牌"):
        stock.closed_daily(CODE)


def test_waiter_rechecks_snapshot_changed_during_single_flight(folder, monkeypatch):
    import threading

    entered, second, release = threading.Event(), threading.Event(), threading.Event()
    snapshot(DAYS[-1])
    cached = cache.cached
    calls = []

    def live(code):
        first = not calls
        calls.append(code)
        if first:
            entered.set()
            assert release.wait(3)
        return frame(price=10 if first else 11)

    def observed(key, ttl, fn):
        if entered.is_set():
            second.set()
        return cached(key, ttl, fn)

    monkeypatch.setattr(stock, "fetch_daily", live)
    monkeypatch.setattr(cache, "cached", observed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(stock.closed_daily, CODE)
        assert entered.wait(3)
        snapshot(DAYS[-1], price=11)
        waiting = pool.submit(stock.closed_daily, CODE)
        assert second.wait(3)
        release.set()
        assert first.result().close.iloc[-1] == 10
        assert waiting.result().close.iloc[-1] == 11
    assert calls == [CODE, CODE]


def test_short_window_on_disk_uses_single_stock_only_if_more_bars_required(folder, monkeypatch):
    daily(folder, DAYS[-1])
    snapshot(DAYS[-1])
    assert len(stock.closed_daily(CODE)) == 1
    monkeypatch.setattr(stock, "fetch_daily", lambda code: frame())
    assert len(stock.closed_daily(CODE, min_bars=3)) == 3


def test_short_local_tail_confirms_price_even_without_fresh_market_snapshot(folder, monkeypatch):
    daily(folder, DAYS[-1])
    monkeypatch.setattr(stock, "fetch_daily", lambda code: frame(price=9.99))
    with pytest.raises(history.HistoryUnavailable, match="不一致"):
        stock.closed_daily(CODE, min_bars=3)
