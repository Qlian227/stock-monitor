from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import pytest
from stock_monitor.config import get_settings
from stock_monitor.datasource import local, alternate, history, listings


def test_shared_market_single_fetch(tmp_db, monkeypatch, tmp_path):
    folder = tmp_path / "shared"
    monkeypatch.setattr(get_settings(), "market_data_dir", str(folder))
    calls = []
    def fetch():
        calls.append(1)
        return {"source": "测试"}
    with ThreadPoolExecutor(5) as pool:
        result = list(pool.map(lambda _: local.public_snapshot("market", fetch), range(5)))
    assert len(calls) == 1 and len(result) == 5
    assert local.close_path("market").parent == folder and tmp_db.parent != folder


def test_expired_not_republished(tmp_db):
    stamp = int(datetime(2026, 12, 14, 15, tzinfo=local.CN).timestamp())
    data = {"rows": [{"f124": stamp}], "date": "2026-12-14"}
    local.public_snapshot("market", lambda: data)
    with pytest.raises(ValueError):
        local.public_snapshot("market", lambda: None, ttl=0)
    assert local.display_only("market")[0] == data


def test_bad_quote():
    now = datetime(2026, 12, 15, 10, tzinfo=local.CN)
    row = dict(price=12, prev_close=10, high=12, low=10, volume=200, name="样例",
               quote_time=int(now.timestamp()), pct_change=20)
    assert alternate.validated(row, now)
    for change in (dict(price=0), dict(volume=0), dict(high=11), dict(pct_change=7),
                   dict(quote_time=row["quote_time"]-86400), dict(quote_time=row["quote_time"]+100)):
        assert not alternate.validated({**row, **change}, now)


def test_switch_source(tmp_db, monkeypatch):
    monkeypatch.setattr(listings, "stock_directory", lambda: range(5000))
    monkeypatch.setattr(listings, "_east_market", lambda _: 1/0)
    def fetch(codes, name):
        if name == "腾讯":
            raise ValueError()
        return {"source": name}
    monkeypatch.setattr(alternate, "market", fetch)
    assert listings._load_market()["source"] == "新浪"
    assert local.feed_status()["腾讯"]["state"] == "失败"


def test_history_without_spot(monkeypatch):
    monkeypatch.setattr(history.trading_days, "trade_dates", lambda: ("2026-12-14", "2026-12-15"))
    monkeypatch.setattr(history, "cutoff", lambda: "2026-12-14")
    monkeypatch.setattr(listings, "market_snapshot", lambda: pytest.fail("不应依赖快照"))
    assert history.latest_closed() == "2026-12-14"


def test_intraday_index_uses_current_price_not_last_closed(monkeypatch):
    import pandas as pd
    from stock_monitor import cache, trading_days
    from stock_monitor.datasource import market, kline
    days = ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]
    monkeypatch.setattr(trading_days, "trade_dates", lambda: days)
    monkeypatch.setattr(kline, "fetch_kline", lambda *a, **kw: pd.DataFrame({"date":days[:-1],"close":[100,101,102,103,104]}))
    q = dict(name="上证指数", price=107, quote_time=int(datetime(2026,12,15,10,tzinfo=local.CN).timestamp()))
    cache.invalidate("idx_base:")
    assert market._index_with_trend(q)["pct_change_5d"] == 7
    cache.invalidate("idx_base:")


@pytest.mark.parametrize("symbol,quantity,lots", [("688001", "2122056", 21220.56), ("002639", "21220", 21220)])
def test_tencent_volume_units(symbol, quantity, lots):
    from stock_monitor.datasource import kline
    fields = [""] * 40
    fields[2:7] = [symbol, "33.91", "34.09", "33.89", quantity]
    fields[35] = f"33.91/{quantity}/70842903"
    fields[37] = "7084"
    row = kline._parse_spot(symbol,"~".join(fields))
    assert row["volume"] == pytest.approx(lots)
    assert row["amount"] == 70842903
