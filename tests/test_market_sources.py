"""行情切源与口径回归。仅使用本地合成数据。"""
import json
from datetime import datetime

import httpx
import pytest

from stock_monitor import cache, intraday, scanner
from stock_monitor.datasource import board, em, kline, listings, market, stock


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_db):
    cache.invalidate()
    def offline(*args, **kwargs):
        pytest.fail("不应访问外网")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", offline)
    yield
    cache.invalidate()


def response(payload):
    return httpx.Response(200, json=payload, request=httpx.Request("GET", "https://example.invalid"))


@pytest.mark.parametrize("code,tc,secid", [
    ("562590", "sh562590", "1.562590"), ("SZ000001", "sz000001", "0.000001"),
    ("sh600519", "sh600519", "1.600519"), ("920000", "bj920000", "0.920000"),
])
def test_symbol_routing(monkeypatch, code, tc, secid):
    monkeypatch.setattr(kline, "fetch_kline", lambda sym, **kw: sym)
    assert stock.fetch_daily(code) == tc
    assert em.secid_of(code) == secid


def candle(day, price):
    return dict(day=day, open=price, high=price, low=price, close=price, volume="5200")


@pytest.mark.parametrize("factor,price", [({"f": "2"}, 20), ({"f": "1", "s": "3", "u": "0"}, 30)])
def test_qfq_only_on_and_after_effective_date(monkeypatch, factor, price):
    calls = []
    def fetch(url, **kwargs):
        if not url.endswith("qfq.js"):
            return response([candle("2026-12-11", 11), candle("2026-12-10", price)])
        calls.append(url)
        factors = {"total": 2, "data": [{"d": "2026-12-11", "f": "1"}, {"d": "1900-01-01", **factor}]}
        return httpx.Response(200, text="var sh562590qfq=" + json.dumps(factors) + "\n/* comment */",
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(kline._client, "get", fetch)
    frame = stock.fetch_daily("562590")
    assert frame.close.tolist() == [10, 11] and frame.volume.tolist() == [52, 52]
    assert stock.fetch_daily("562590").attrs["source"] == "新浪" and len(calls) == 1
    assert kline.fetch_kline("sh562590", fq="").close.tolist() == [price, 11]


def test_wrong_factor_falls_back_to_adjusted_series(monkeypatch):
    def fetch(url, params=None, **kw):
        if "push2his" in url:
            assert params["fqt"] == 1 and params["secid"] == "1.600519"
            return response({"data": {"market": 1, "code": "600519", "klines": ["2026-12-11,11,12,13,10,200"]}})
        if url.endswith(".js"):
            return httpx.Response(200, text="var sh600000qfq={}", request=httpx.Request("GET", url))
        return response([candle("2026-12-11", 50)])
    monkeypatch.setattr(kline._client, "get", fetch)
    df = stock.fetch_daily("600519")
    assert df.attrs["source"] == "东财" and df.close.iloc[-1] == 12


def test_network_failure_has_short_backoff(monkeypatch):
    calls = []
    def unavailable(*a):
        calls.append(1)
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(kline, "_sina", unavailable)
    monkeypatch.setattr(kline, "_eastmoney", lambda *a: "fallback")
    assert stock.fetch_daily("600519") == stock.fetch_daily("000858") == "fallback"
    assert calls == [1]
    cache.invalidate("kline:down:")
    stock.fetch_daily("600519")
    assert len(calls) == 2


def test_index_mapping_and_us_five_day_return(monkeypatch):
    def feed(path, params):
        assert params["secids"] == "1.000001,100.NDX"
        return {"data": {"diff": [{"f13": 100, "f12": "NDX", "f2": 110, "f3": 2, "f4": 2, "f109": 999},
                                  {"f13": 1, "f12": "000001", "f2": 5, "f3": 1, "f4": 1, "f109": 2}]}}
    monkeypatch.setattr(em, "_get", feed)
    china, us = em.index_snapshot(["上证指数", "纳斯达克"])
    assert market._index_with_trend(china)["pct_change_5d"] == 2
    rows = [[f"2026-12-0{i}", 100, 110 if i == 6 else 100, 110, 100, 1] for i in range(1, 7)]
    monkeypatch.setattr(kline._client, "get", lambda *a, **kw: response({"data": {"us.IXIC": {"day": rows}}}))
    assert market._index_with_trend(us)["pct_change_5d"] == 10


def quote(i):
    return {"f2": 10, "f3": 4, "f8": 4, "f10": 3, "f12": f"{i:06}", "f13": 0, "f14": "样例",
            "f20": i, "f24": 12, "f62": 3e6, "f100": "银行Ⅱ", "f109": 1, "f115": 12,
            "f124": int(datetime.fromisoformat("2026-12-11T15:00:00+08:00").timestamp())}


def test_shared_snapshot_filters_old_and_halted_and_preserves_bank(monkeypatch):
    rows = [quote(i) for i in range(1, 21)]
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 11, 15, 1, tzinfo=tz)
    monkeypatch.setattr(listings, "datetime", Clock)
    rows[1]["f124"] -= 86400
    rows[2]["f2"] = "-"
    monkeypatch.setattr(listings, "_cninfo", lambda: [r["f12"] for r in rows])
    calls = []
    def batch(path, params, **kw):
        assert path == "/api/qt/ulist.np/get"
        calls.append(params["secids"])
        return {"data": {"diff": [dict(rows[0], f13=1)] + rows}}
    monkeypatch.setattr(em, "_get", batch)
    scan = scanner.market_scan()
    assert (scan["quote_date"], scan["directory_size"], scan["pool_size"]) == ("2026-12-11", 20, 18)
    all_rows = listings.market_snapshot()["rows"]
    assert len(all_rows) == 18 and all_rows[0]["f13"] == 0
    assert len(calls) == 1
    assert scanner._rank([{"f109": "-"}, {"f109": 1}, {"f109": -5}], "f109", 0, 1) == [{"f109": -5}]


def test_incomplete_or_wrong_exchange_never_published(monkeypatch):
    monkeypatch.setattr(em, "_get", lambda *a, **kw: {"data": {"diff": [quote(1)]}})
    for codes in [["1.000001"], ["0.000001", "0.000002"]]:
        with pytest.raises(ValueError, match="缺失或代码不符"):
            listings._batch(codes, "f12,f13")
    monkeypatch.setattr(listings, "_cninfo", lambda: ["000001"])
    with pytest.raises(ValueError):
        listings.market_snapshot()
    assert cache.peek("listings:market") is None


def test_sector_flow_excludes_other_levels_and_incomplete_totals(monkeypatch):
    rows = [dict(quote(i), f12=f"BK{i:04}", f14=f"行业{i}", level=str(i), f62=i) for i in range(1, 4)]
    monkeypatch.setattr(listings, "board_quotes", lambda: rows)
    levels = {r["f12"]: r["level"] for r in rows}
    monkeypatch.setattr(listings, "board_levels", lambda: levels)
    assert [r["main_net"] for r in em.industry_fund_flow()] == [2]
    assert board.industry_boards()["行业2"]["code"] == "BK0002"
    levels["BK0004"] = "2"
    with pytest.raises(ValueError, match="不完整"):
        em.industry_fund_flow()


def test_board_constituents_reuse_market_sort_by_cap_or_pct(monkeypatch):
    monkeypatch.setattr(listings, "board_levels", lambda: {"BK0475": "concept"})
    cache.store("listings:market", 120, {"rows": [dict(quote(1), f3=5), quote(2), quote(3)]})
    monkeypatch.setattr(listings, "_members", lambda code: ["000001", "000002"])
    assert board.board_constituents("BK0475", n=1)[0]["code"] == "000002"
    assert em.board_constituents("BK0475", limit=1)[0]["symbol"] == "000001"
    with pytest.raises(ValueError, match="格式"):
        listings._report(1, 'BK0")')


def test_minute_backup_validates_day_and_sums_incremental_volume(monkeypatch):
    monkeypatch.setattr(intraday, "minute_summary", lambda *args: None)
    data = {"code": "600519", "market": 1, "trends": [
        "2026-12-11 09:30,10,10,10,10,1,1000,10", "2026-12-11 09:31,10,11,11,9,2,2000,10"]}
    monkeypatch.setattr(em, "_get", lambda *a, **kw: {"data": data})
    assert intraday.day_context("600519", "2026-12-12") is None
    assert intraday.day_context("600519", "2026-12-11") == {
        "date": "20261211", "source": "em_minute", "high": 11, "low": 9, "last": 11,
        "cum_volume": 3, "cum_amount": 3000, "vwap": 10}


def test_fund_flow_history_and_single_day_fallback(monkeypatch):
    rows = [f"2026-12-{i:02},1,2,3,4,5" for i in range(7, 12)]
    data = {"market": 1, "code": "600519", "klines": rows[::-1]}
    monkeypatch.setattr(em._client, "get", lambda *a, **kw: response({"data": data}))
    assert [r["date"] for r in em.fund_flow("600519")] == [r.split(",")[0] for r in rows]
    data["klines"] = []
    monkeypatch.setattr(em, "_get", lambda *a, **kw: {"data": {"market": 1, "code": "600519", "klines": rows[-1:]}})
    assert len(em.fund_flow("600519")) == 1


def test_stock_directory_is_cached_but_not_quotes(tmp_db, monkeypatch):
    codes = [f"{i:06}" for i in range(4800)] + ["600001", "300001", "688001"]
    calls = []
    def fetch(*a, **kw):
        calls.append(1)
        return response({"stockList": [{"code": c, "category": "A股"} for c in codes + ["920000"]]})
    monkeypatch.setattr(em._client, "get", fetch)
    assert set(listings.stock_directory()) == set(codes)
    saved = tmp_db.parent / "cninfo-stocks.json"
    assert set(json.loads(saved.read_text())) == {"window", "stocks"}
    cache.invalidate()
    assert set(listings.stock_directory()) == set(codes) and len(calls) == 1
    saved.write_text('{"window":-1,"stocks":{}}')
    cache.invalidate()
    assert len(listings.stock_directory()) == len(codes) and len(calls) == 2


def test_bad_candles_do_not_reach_indicators():
    with pytest.raises(ValueError):
        kline._frame([["2026-10-15", 5, 5, 4, 3, 0]], "测试")
    with pytest.raises(ValueError):
        kline._frame([["2026-10-15", 5, 5, 6, 3, 0]] * 2, "测试")


def test_composite_can_reuse_recent_heartbeat_closes(monkeypatch):
    from stock_monitor import bottom
    import pandas as pd
    frame = pd.DataFrame({"date": pd.bdate_range("2026-06-01", periods=80), "close": range(1, 81)})
    symbols = ["600001", "600002", "600003"]
    for symbol in symbols:
        stock.remember_closes(symbol, frame)
    monkeypatch.setattr(board, "board_constituents", lambda code, n: [{"code": s} for s in symbols])
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **kw: pytest.fail("重复下载日 K"))
    assert bottom._composite_trend("BK0001")["chg_60d"] == 300


def test_only_reuse_confirmed_close_before_next_session(tmp_db, monkeypatch):
    from stock_monitor.datasource import local

    class Clock(datetime):
        current = "2026-12-11T16:30"

        @classmethod
        def now(cls, tz):
            return cls.fromisoformat(cls.current).replace(tzinfo=tz)

    monkeypatch.setattr(local, "datetime", Clock)
    calls = []

    def fetch():
        calls.append(1)
        return {"date": "2026-12-11", "value": len(calls)}

    def value():
        return local.at_close("sample", fetch, lambda data: data["date"])["value"]

    assert value() == 1
    for dt in ("2026-12-11T23:59", "2026-12-12T06:30", "2026-12-13T20:00", "2026-12-14T08:59"):
        Clock.current = dt
        assert value() == 1
    for dt in ("2026-12-14T09:00", "2026-12-14T13:30", "2026-12-14T16:29"):
        Clock.current = dt
        assert local._close_day(Clock.now(local.CN)) is None
        assert value() > 1
    Clock.current = "2026-12-14T16:30"
    assert value() == 5
    assert value() == 6
    (tmp_db.parent / "close-sample.json").write_text('{"date":')
    Clock.current = "2026-12-12T10:00"
    assert value() == 7 and value() == 7
