"""实时行情批量接口测试：mock 东财响应，不触网。"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from stock_monitor import cache, monitor, quotes
from stock_monitor.datasource import em, kline
from stock_monitor.datasource import stock as stock_facade


def test_kline_fetch_spot_parses_tencent_payload(monkeypatch):
    """腾讯快照兜底解析：GBK 载荷按实测字段位（1名/2码/3价/4昨收/32涨跌%/37额万）还原。"""
    f = [""] * 40
    f[1], f[2], f[3], f[4], f[5], f[6] = "贵州茅台", "600519", "1238.30", "1251.24", "1250.01", "9363"
    f[31], f[32], f[33], f[34], f[37] = "-12.94", "-1.03", "1256.13", "1238.00", "116444"
    payload = 'v_sh600519="' + "~".join(f) + '";'

    class FakeResp:
        content = payload.encode("gbk")

        def raise_for_status(self):
            pass

    monkeypatch.setattr(kline._client, "get", lambda url, headers=None, timeout=None: FakeResp())
    out = kline.fetch_spot("600519")
    assert out["name"] == "贵州茅台" and out["code"] == "600519"
    assert out["price"] == 1238.30 and out["prev_close"] == 1251.24
    assert out["pct_change"] == -1.03 and out["amount"] == 116444 * 10000


def test_fetch_spot_falls_back_to_tencent(monkeypatch):
    """东财快照断连 → 门面直接走腾讯兜底（push2delay 间歇断连时的 002353 场景）。"""

    def em_boom(s):
        raise RuntimeError("server disconnected")

    monkeypatch.setattr(stock_facade, "_now", lambda: NOW)
    monkeypatch.setattr(stock_facade.em, "stock_spot", em_boom)
    monkeypatch.setattr(stock_facade.kline, "fetch_spot",
                        lambda s: q(118.18, name="杰瑞股份", code=s, high=120))
    assert stock_facade.fetch_spot("002353")["price"] == 118.18


def test_batch_spot_parses_diff_list(monkeypatch):
    fake = {"data": {"diff": [
        {"f1": 2, "f2": 129088, "f3": -141, "f12": "600519", "f14": "贵州茅台"},
        {"f1": 2, "f2": 370, "f3": -819, "f12": "002437", "f14": "誉衡药业"},
    ]}}
    monkeypatch.setattr(em, "_get", lambda path, params: fake)
    out = em.batch_spot(["600519", "002437"])
    assert out["600519"]["price"] == 1290.88
    assert out["600519"]["pct_change"] == -1.41
    assert out["002437"]["price"] == 3.7


def test_batch_spot_etf_three_decimals(monkeypatch):
    """回归：批量接口 f59 不是精度字段（返回 0.0），3 位小数沪市 ETF 曾被放大 10 倍（9.22）。
    必须用 f1（f2 的精度）还原。"""
    fake = {"data": {"diff": [
        {"f1": 3, "f2": 922, "f3": -191, "f12": "562590", "f14": "半导体设备ETF华夏"},
    ]}}
    monkeypatch.setattr(em, "_get", lambda path, params: fake)
    assert em.batch_spot(["562590"])["562590"]["price"] == 0.922


def test_batch_spot_handles_dict_diff(monkeypatch):
    """东财部分场景 diff 返回 {secid: row} 对象。"""
    fake = {"data": {"diff": {"1.600519": {"f1": 2, "f2": 129088, "f3": -141, "f12": "600519", "f14": "贵州茅台"}}}}
    monkeypatch.setattr(em, "_get", lambda path, params: fake)
    out = em.batch_spot(["600519"])
    assert out["600519"]["price"] == 1290.88


def test_batch_spot_empty(monkeypatch):
    monkeypatch.setattr(em, "_get", lambda path, params: {})
    assert em.batch_spot([]) == {}
    assert em.batch_spot(["600519"]) == {}


class TestSecidOf:
    """市场前缀路由：沪 5/6/9（含 ETF），深 0/1/2/3，北交 4/8。"""

    def test_sh_stock_and_etf(self):
        assert em.secid_of("600519") == "1.600519"
        assert em.secid_of("562590") == "1.562590"  # 沪市 ETF（回归：曾错归深市取不到行情）
        assert em.secid_of("900901") == "1.900901"  # 沪市 B 股

    def test_sz_and_bj(self):
        assert em.secid_of("000858") == "0.000858"
        assert em.secid_of("300750") == "0.300750"
        assert em.secid_of("159915") == "0.159915"  # 深市 ETF
        assert em.secid_of("831010") == "0.831010"  # 北交所

    def test_prefixed_input(self):
        assert em.secid_of("sh600519") == "1.600519"
        assert em.secid_of("SZ159915") == "0.159915"


NOW = datetime(2026, 12, 11, 10, 20, tzinfo=monitor.CN)


def q(price, delay=1, **kwargs):
    return {"price": price, "quote_time": int(NOW.timestamp()) - delay, "pct_change": 2.0, "high": 15, **kwargs}


@pytest.fixture
def quotes_feed(monkeypatch):
    cache.invalidate()
    seen = []
    monkeypatch.setattr(quotes, "_now", lambda: NOW)
    monkeypatch.setattr(monitor, "evaluate", lambda rows, source: seen.append(rows))
    monkeypatch.setattr(kline, "batch_spot", lambda symbols: {})
    monkeypatch.setattr(stock_facade, "fetch_spot", lambda s: pytest.fail("不应逐只补拉"))
    yield seen
    cache.invalidate()


def test_empty_or_partial_batch_retries_only_missing(quotes_feed, monkeypatch):
    calls = []
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: {"600001": q(10)})
    monkeypatch.setattr(kline, "batch_spot", lambda symbols: calls.append(symbols) or {"600002": q(11)})
    snap = quotes.snapshot(["600002", "600001"])
    assert calls == [["600002"]]
    assert snap["source"] == "多源" and snap["quotes"]["600001"]["source"] == "东财"
    assert snap["quotes"]["600002"]["source"] == "腾讯"
    assert len(quotes_feed) == 1 and len(quotes_feed[0]) == 2


def test_late_or_missing_time_replaced_by_fresh_batch(quotes_feed, monkeypatch):
    calls = []
    bad = {"600001": q(10, delay=450), "600002": q(12, quote_time=None),
           "600003": q(11, delay=-60), "600004": q(8)}
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: bad)
    monkeypatch.setattr(kline, "batch_spot", lambda symbols: calls.append(symbols) or {s:q(13) for s in symbols})
    rows = quotes.snapshot(list(bad))["quotes"]
    assert calls == [["600001", "600002", "600003"]]
    assert [rows[s]["price"] for s in sorted(rows)] == [13, 13, 13, 8]
    assert all(not row["stale"] for row in rows.values())


def test_bad_feed_cannot_poison_json(quotes_feed, monkeypatch):
    rows = {"600001": q(float("nan")), "600002": q(8, high=float("inf"), pct_change=float("nan")),
            "600003": q(9, high=6, quote_time=float("inf")), "600004": None, "600005": q(True)}
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: rows)
    result = quotes.snapshot(list(rows))
    json.dumps(result, allow_nan=False)
    assert result["quotes"].keys() == {"600002", "600003"}
    assert result["quotes"]["600002"]["high"] is None and result["quotes"]["600002"]["pct_change"] is None
    assert result["quotes"]["600003"]["stale"] and result["quotes"]["600003"]["quote_time"] is None


def test_quote_time_never_rewinds_and_no_replay_on_outage(quotes_feed, monkeypatch):
    def old(symbols, **kw):
        return {"600001": q(6, delay=45)}
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: {"600001": q(10)})
    initial = quotes.snapshot(["600001"])["quotes"]["600001"]
    cache.invalidate("quotes:")
    monkeypatch.setattr(em, "batch_spot", old)
    later = quotes.snapshot(["600001", "600002"])["quotes"]["600001"]
    assert later["price"] == 10 and later["quote_time"] == initial["quote_time"]
    cache.invalidate("quotes:")
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: {})
    last = quotes.snapshot(["600001"])["quotes"]["600001"]
    assert last["price"] == 10 and last["stale"]
    assert len(quotes_feed) == 1


def test_slow_partial_return_joins_single_inflight_request(quotes_feed, monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = []

    def slow(symbols):
        calls.append(symbols)
        started.set()
        release.wait(3)
        return {"600002": q(11)}

    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: {"600001": q(10)})
    monkeypatch.setattr(kline, "batch_spot", slow)
    symbols = ["600001", "600002"]
    try:
        with ThreadPoolExecutor(max_workers=5) as workers:
            requests = [workers.submit(quotes.snapshot, symbols) for _ in range(5)]
            assert started.wait(1)
            for req in requests:
                partial = req.result(timeout=1)
                assert partial["pending"] and partial["quotes"]["600001"]["price"] == 10
            assert calls == [["600002"]]
    finally:
        release.set()
    assert quotes.snapshot(symbols)["quotes"]["600002"]["price"] == 11
    assert len(calls) == 1 and len(quotes_feed) == 1


def test_secondary_can_publish_before_primary_times_out(quotes_feed, monkeypatch):
    ready, release = threading.Event(), threading.Event()

    def slow(symbols, **kwargs):
        release.wait(3)
        return {"600001": q(9, delay=30)}

    def secondary(symbols):
        ready.set()
        return {"600001": q(11)}

    monkeypatch.setattr(em, "batch_spot", slow)
    monkeypatch.setattr(kline, "batch_spot", secondary)
    try:
        assert quotes.snapshot(["600001"])["pending"]
        assert ready.wait(1)
        result = quotes.snapshot(["600001"])
        assert result["pending"] and result["quotes"]["600001"]["price"] == 11
    finally:
        release.set()
    final = quotes.snapshot(["600001"])
    assert final["source"] == "腾讯" and final["quotes"]["600001"]["price"] == 11
    assert len(quotes_feed) == 1


def test_postmarket_stamp_cannot_displace_valid_last_trade(quotes_feed, monkeypatch):
    close = NOW.replace(hour=15, minute=0)
    monkeypatch.setattr(quotes, "_now", lambda: close + timedelta(seconds=2))
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: {"600001": q(9, quote_time=int(close.timestamp()) + 1)})
    monkeypatch.setattr(kline, "batch_spot", lambda syms: {"600001": q(11, quote_time=int(close.timestamp()))})
    row = quotes.snapshot(["600001"])["quotes"]["600001"]
    assert not row["stale"] and row["price"] == 11 and row["source"] == "腾讯"


def test_halt_does_not_revive_old_trade(quotes_feed, monkeypatch):
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: {"600001": q(10)})
    quotes.snapshot(["600001"])
    cache.invalidate("quotes:")
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: {"600001": q(10, delay=0, halted=True)})
    row = quotes.snapshot(["600001"])["quotes"]["600001"]
    assert row["halted"] and row["stale"]


def test_compare_delayed_market_data_before_it_expires(quotes_feed, monkeypatch):
    monkeypatch.setattr(em, "batch_spot", lambda *a, **kw: {"600001": q(9, delay=80)})
    monkeypatch.setattr(kline, "batch_spot", lambda symbols: {"600001": q(11, delay=2)})
    row = quotes.snapshot(["600001"])["quotes"]["600001"]
    assert row["source"] == "腾讯" and row["price"] == 11 and not row["stale"]
