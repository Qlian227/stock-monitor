"""日线窗口只使用已收盘行情，增量同步及缓存可独立离线验证。"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import httpx
import numpy as np
import pytest

from stock_monitor import trading_days
from stock_monitor.datasource import history

DAYS = ("2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11")
DAY = DAYS[-1]


class Clock(datetime):
    hour_of_day = 17

    @classmethod
    def now(cls, tz):
        return cls(2026, 12, 11, cls.hour_of_day, tzinfo=tz)


@pytest.fixture(autouse=True)
def local_only(tmp_db, monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("本地日线读取不应联网")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)
    monkeypatch.setattr(trading_days, "trade_dates", blocked)
    monkeypatch.setattr(history, "datetime", Clock)
    monkeypatch.setattr(history, "_MIN_SYMBOLS", 2)
    monkeypatch.setattr(history, "_INTERVAL", 0)
    monkeypatch.setattr(history, "_next_request", 0)
    (tmp_db.parent / "close-dates.json").write_text(json.dumps(DAYS))
    folder = tmp_db.parent / "market-days"
    folder.mkdir()
    return folder


def csv_bytes(day, prices=(10, 9), extra="", count=2):
    base = "symbol,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount\n"
    c, p = prices
    rows = "".join(
        f"{i:06}.SZ,{day.replace('-', '')},{c},{c+1},{c-1},{c},{p},,,100.5,{c * 10.05}\n"
        for i in range(1, count + 1))
    return (base + rows + extra).encode()


def save(folder, day, **kwargs):
    (folder / (day + ".csv")).write_bytes(csv_bytes(day, **kwargs))


def test_only_closed_trading_days(local_only, monkeypatch):
    folder = local_only
    for day in DAYS:
        save(folder, day)
    monkeypatch.setattr(Clock, "hour_of_day", 15)
    assert history.window(DAY, bars=3).dates == DAYS[:-1]
    assert history.status()["last_day"] == DAYS[-2]
    monkeypatch.setattr(Clock, "hour_of_day", 16)
    assert history.window(DAY, bars=3).dates == DAYS[1:]
    assert history.window(DAYS[-2], bars=2).dates == DAYS[1:3]
    with pytest.raises(history.HistoryUnavailable):
        history.window("2026-12-14", bars=1)
    (folder.parent / "close-dates.json").write_text(json.dumps([DAY, DAY]))
    with pytest.raises(history.HistoryUnavailable):
        history.window(DAY, bars=1)


def test_invalid_calendar_never_uses_estimated_weekdays(local_only, monkeypatch):
    folder = local_only
    (folder.parent / "close-dates.json").unlink()
    monkeypatch.setattr(trading_days, "trade_dates", lambda: DAYS + ("2029-12-31",))
    with pytest.raises(history.HistoryUnavailable):
        history.window(DAY, bars=2, sync=True)
    assert not (folder.parent / "close-dates.json").exists()


def test_history_rejects_wrong_day_duplicates_partial_and_bad_prices(local_only, monkeypatch):
    monkeypatch.setattr(history, "_MIN_SYMBOLS", 4600)
    day = "20261211"
    extra = "".join([
        f"600000.SZ,{day},10,11,9,10,9,,,100,100\n",  # 交易所不符
        f"600001.SH,{day},10,11,9,nan,9,,,100,5\n",
        f"600002.SH,{day},10,11,9,10,9,,,0,5\n",
        f"600003.SH,{day},10,11,9,10,9,,,inf,5\n",
        f"600004.SH,{day},10,9,9,10,9,,,100,100\n",
        f"600005.SH,{day},10,11,9,10,9,,,100,\n",  # 成交额允许缺失
    ])
    save(local_only, DAY, extra=extra, count=4600)
    w = history.window(DAY, bars=1)
    assert len(w.symbols) == 4601 and w.symbols[-1] == "600005"
    assert np.isnan(w.amount[-1, 0])
    p = local_only / (DAY + ".csv")
    p.write_bytes(csv_bytes(DAYS[-2], count=4600))
    with pytest.raises(history.HistoryUnavailable, match="日期"):
        history.window(DAY, bars=1)
    p.write_bytes(csv_bytes(DAY, count=4600, extra=f"000001.SZ,{day},10,11,9,10,9,,,100,100\n"))
    with pytest.raises(history.HistoryUnavailable, match="重复"):
        history.window(DAY, bars=1)
    p.write_bytes(csv_bytes(DAY, count=1))
    with pytest.raises(history.HistoryUnavailable, match="不完整"):
        history.window(DAY, bars=1)


def test_adjusted_ohlc_latest_anchor_and_units(local_only):
    folder = local_only
    for day, prices in zip(DAYS, [(10, 9), (5, 5), (6, 5), (4, 3)]):
        save(folder, day, prices=prices)
    w = history.window(DAY, bars=4)
    assert w.symbols == ("000001", "000002")
    assert w.dates == DAYS
    np.testing.assert_allclose(w.close[0], [2.5, 2.5, 3., 4.])
    np.testing.assert_allclose(w.open[0], w.close[0])
    np.testing.assert_allclose(w.high[0], [2.75, 3., 3.5, 5.])
    np.testing.assert_allclose(w.low[0], [2.25, 2., 2.5, 3.])
    np.testing.assert_allclose(w.volume[0], [100.5]*4)
    np.testing.assert_allclose(w.amount[0], [100500., 50250., 60300., 40200.])
    assert w.complete.all() and not w.close.flags.writeable
    assert w.frame("000002").date.tolist() == list(DAYS)
    assert w.frame("600999").empty
    # 截到历史时点，不能借用之后发生的除权或日线。
    at_then = history.window(DAYS[2], bars=3)
    np.testing.assert_allclose(at_then.close[0], [5., 5., 6.])


def test_partial_tail_and_gap_not_forward_filled(local_only):
    for day in DAYS[1:]:
        payload = f"600001.SH,{day.replace('-', '')},10,11,9,10,9,,,100,100\n"
        save(local_only, day, extra=payload if day != DAYS[2] else "")
    with pytest.raises(history.HistoryUnavailable):
        history.window(DAY, bars=4)
    w = history.window(DAY, bars=121, partial=True)
    assert w.dates == DAYS[1:]
    assert w.complete.tolist() == [True, True, False]
    assert np.isnan(w.close[-1, 1])
    assert w.frame("600001").date.tolist() == [DAY]
    status = history.status()
    assert status["done"] == 3 and status["total"] == 121 and status["missing"] == 118
    assert status["first_day"] == DAYS[1] and status["last_day"] == DAY
    (local_only / (DAY + ".csv")).unlink()
    with pytest.raises(history.HistoryUnavailable):
        history.window(DAY, bars=121, partial=True)


def test_download_resume_never_publishes_invalid_day(local_only, monkeypatch):
    calls, progress = [], []
    responses = iter([csv_bytes(DAY), b"bad file", csv_bytes(DAYS[-2])])

    def fetch(self, url):
        calls.append(url.split("/")[-1])
        return httpx.Response(200, content=next(responses), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", fetch)
    with pytest.raises(history.HistoryUnavailable):
        history.window(DAY, bars=2, sync=True, progress=lambda *args: progress.append(args))
    assert [p.name for p in local_only.iterdir()] == [DAY + ".csv"]
    for _ in range(2):
        w = history.window(DAY, bars=2, sync=True, progress=lambda *args: progress.append(args))
        assert w.dates == DAYS[-2:] and len(w.symbols) == 2
    assert calls == ["20261211.csv", "20261210.csv", "20261210.csv"]
    assert progress == [(0, 2), (1, 2), (1, 2), (2, 2), (2, 2)]


def test_single_file_in_flight_for_concurrent_research_and_scan(local_only, monkeypatch):
    calls = []

    def fetch(self, url):
        calls.append(url)
        return httpx.Response(200, content=csv_bytes(DAY), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", fetch)
    with ThreadPoolExecutor(max_workers=4) as pool:
        windows = list(pool.map(lambda _: history.window(DAY, bars=1, sync=True), range(4)))
    assert len(calls) == 1
    assert all(w.symbols == ("000001", "000002") for w in windows)


def test_throttled_does_not_clobber_saved_day(local_only, monkeypatch):
    save(local_only, DAY)
    content = (local_only / (DAY + ".csv")).read_bytes()

    def fetch(self, url):
        return httpx.Response(429, headers={"Retry-After": "60"}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", fetch)
    with pytest.raises(history.HistoryUnavailable, match="限流"):
        history.window(DAY, bars=2, sync=True)
    assert (local_only / (DAY + ".csv")).read_bytes() == content
    assert not (local_only / (DAYS[-2] + ".csv")).exists()
    assert history.window(DAY, bars=1).dates == (DAY,)


def test_research_refresh_does_not_shrink_calendar(local_only, monkeypatch):
    # 旧服务保存较长日历，次日数据源仅返回短尾段。月度读取不得删掉全量索引。
    calendar = local_only.parent / "close-dates.json"
    calendar.write_text(json.dumps(DAYS[:-1]))
    monkeypatch.setattr(trading_days, "trade_dates", lambda: DAYS[-2:])
    for day in DAYS:
        save(local_only, day)
    assert history.window(DAY, bars=2, sync=True).dates == DAYS[-2:]
    assert history.window(DAY, bars=4, sync=False).dates == DAYS
    assert history.window(DAYS[1], bars=2).dates == DAYS[:2]


def test_mismatched_reported_changes_do_not_contaminate_prices(local_only):
    extra = "600010.SH,20261211,10,11,9,10,2,0,0,200,200\n"
    save(local_only, DAY, extra=extra)
    assert "600010" not in history.window(DAY, bars=1).symbols


def test_panel_keeps_suspended_and_delisted_history_without_lookahead(local_only):
    # 600001 在第三个交易日起缺席，600002 在最后一天才上市。
    for i, day in enumerate(DAYS):
        text = day.replace("-", "")
        extra = ""
        if i < 2:
            extra += f"600001.SH,{text},10,12,9,11,10,1,10,100,110\n"
        if i == 3:
            extra += f"600002.SH,{text},8,9,7,8,9,-1,-11.1111,120,96\n"
        save(local_only, day, prices=(10, 9) if not i else (5, 5), extra=extra)
    p = history.panel()
    assert p.dates == DAYS and p.symbols == ("000001", "000002", "600001", "600002")
    np.testing.assert_allclose(p.close[0], [10, 5, 5, 5])
    assert p.previous[0, 1] == 5 and p.pct_change[0, 1] == 0
    np.testing.assert_allclose(p.pct_change[2], [10, 10, np.nan, np.nan])
    np.testing.assert_allclose(p.volume[3], [np.nan, np.nan, np.nan, 120])
    assert not p.close.flags.writeable and not p.pct_change.flags.writeable
    w = history.window(DAY, bars=4)
    assert w.close[0, 0] == 5 and np.isnan(w.close[2]).all()
    truncated = history.panel(asof=DAYS[1])
    assert truncated.symbols == p.symbols[:3]
    np.testing.assert_allclose(truncated.pct_change, p.pct_change[:3, :2])


def test_volume_unit_mismatch_rejected(local_only):
    extra = "600010.SH,20261211,10,11,9,10,9,1,11.1111,10000,100\n"
    save(local_only, DAY, extra=extra)
    assert "600010" not in history.window(DAY, bars=1).symbols


def test_all_windows_share_same_date_files(local_only, monkeypatch):
    calendar = local_only.parent / "close-dates.json"
    days = tuple(d.strftime("%Y-%m-%d") for d in history.pd.bdate_range(end=DAY, periods=122))
    calendar.write_text(json.dumps(days))
    for day in days[-121:]:
        save(local_only, day)
    count = 0
    parse = history._parse

    def track(*args):
        nonlocal count
        count += 1
        return parse(*args)

    monkeypatch.setattr(history, "_parse", track)
    w21 = history.window(DAY, bars=21, sync=True)
    w121 = history.window(DAY, bars=121, sync=True)
    assert history.window(DAY, bars=21, sync=True).dates == w21.dates == w121.dates[-21:]
    assert count == 121 and json.loads(calendar.read_text()) == list(days)
    save(local_only, DAY, prices=(11, 10))
    assert history.panel().close[0, -1] == 11
    assert history.window(DAY, bars=21).close[0, -1] == 11
    assert count == 122


def test_long_calendar_disagreement_keeps_local_dates(local_only, monkeypatch):
    calendar = local_only.parent / "close-dates.json"
    saved = [DAYS[0], DAYS[2]]
    calendar.write_text(json.dumps(saved))
    monkeypatch.setattr(trading_days, "trade_dates", lambda: ("2026-12-07",) + DAYS)
    for day in DAYS:
        save(local_only, day)
    with pytest.raises(history.HistoryUnavailable, match="冲突"):
        history.window(DAY, bars=2, sync=True)
    assert json.loads(calendar.read_text()) == saved


def test_non_trading_weekend_cannot_be_treated_as_new_snapshot(local_only, monkeypatch):
    class Saturday(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 12, 12, 11, tzinfo=tz)

    monkeypatch.setattr(history, "datetime", Saturday)
    save(local_only, DAY)
    with pytest.raises(history.HistoryUnavailable):
        history.window("2026-12-12", bars=1)
    assert history.window(DAY, bars=1).dates == (DAY,)


def test_closed_days_uses_calendar_without_requiring_price_files(local_only, monkeypatch):
    monkeypatch.setattr(Clock, "hour_of_day", 11)
    assert history.closed_days() == list(DAYS[:-1])
    assert history.status()["last_day"] is None
    assert history.expected_day({"date": DAY}) == DAYS[-2]
    monkeypatch.setattr(Clock, "hour_of_day", 16)
    assert history.closed_days() == list(DAYS)
    calendar = local_only.parent / "close-dates.json"
    for invalid in [[*DAYS, "2026-12-14"], ["2025-W50-5"], [DAY, DAY], ["2026-12-06"]]:
        calendar.write_text(json.dumps(invalid))
        assert history.closed_days() == []
    calendar.unlink()
    assert history.closed_days() == []


def reset_memory():
    history._daily.cache_clear()
    history._assemble.cache_clear()
    history._saved_days.cache_clear()


def test_numeric_cache_across_processes_incremental_and_read_only(local_only, monkeypatch):
    for day in DAYS:
        save(local_only, day)
    target = local_only.parent / "market-bars-v1.npz"
    first = history.window(DAY, bars=4)
    assert not target.exists()
    history.window(DAY, bars=4, sync=True)
    assert target.exists()
    with np.load(target, allow_pickle=False) as archive:
        assert len(archive.files) == len(DAYS)
        assert all(archive[k].dtype == np.float64 for k in archive.files)
    reset_memory()
    calls = []
    parse = history._parse

    def observe(raw, day):
        calls.append(day)
        return parse(raw, day)

    monkeypatch.setattr(history, "_parse", observe)
    current = history.window(DAY, bars=4)
    np.testing.assert_array_equal(current.close, first.close)
    assert not calls
    save(local_only, DAY, prices=(11, 10))
    reset_memory()
    assert history.window(DAY, bars=2, sync=True).close[0, -1] == 11
    assert calls == [DAY]
    reset_memory()
    assert history.window(DAY, bars=4).close[0, -1] == 11
    assert calls == [DAY]
    (local_only / (DAY + ".csv")).unlink()
    with pytest.raises(history.HistoryUnavailable):
        history.window(DAY, bars=4, partial=True)


def test_corrupt_numeric_cache_falls_back_to_csv_and_repairs_only_on_sync(local_only):
    for day in DAYS:
        save(local_only, day)
    first = history.window(DAY, bars=4, sync=True)
    target = local_only.parent / "market-bars-v1.npz"
    reference = target.read_bytes()
    damaged = bytearray(reference)
    damaged[len(damaged)//3] ^= 1
    for bad in [b"not a zip", reference[:200], bytes(damaged)]:
        target.write_bytes(bad)
        reset_memory()
        np.testing.assert_array_equal(history.window(DAY, bars=4).close, first.close)
        assert target.read_bytes() == bad
        history.window(DAY, bars=4, sync=True)
        assert target.read_bytes() != bad


def test_existing_cache_survives_writer_error(local_only, monkeypatch):
    for day in DAYS:
        save(local_only, day)
    history.window(DAY, bars=3, sync=True)
    target = local_only.parent / "market-bars-v1.npz"
    before = target.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    assert history.window(DAY, bars=4, sync=True).dates == DAYS
    assert target.read_bytes() == before


def test_manual_csv_edit_with_same_size_and_restored_mtime_invalidates_cache(local_only):
    import os

    save(local_only, DAY, prices=(10, 10))
    history.window(DAY, bars=1, sync=True)
    path = local_only / (DAY + ".csv")
    before = path.stat()
    # 保持字节数和 mtime 不变，只修改一条合法日线。
    path.write_bytes(path.read_bytes().replace(b",10,11,9,10,10,", b",10,11,9,11,10,", 1))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    reset_memory()
    assert history.window(DAY, bars=1).close[0, -1] == 11


def test_sync_recovers_missing_cache_without_restart(local_only):
    save(local_only, DAY)
    history.window(DAY, bars=1, sync=True)
    target = local_only.parent / "market-bars-v1.npz"
    target.unlink()
    history.window(DAY, bars=1, sync=True)
    assert target.exists()


def test_repacked_invalid_values_are_not_trusted(local_only):
    save(local_only, DAY)
    history.window(DAY, bars=1, sync=True)
    target = local_only.parent / "market-bars-v1.npz"
    with np.load(target, allow_pickle=False) as archive:
        key = archive.files[0]
        values = archive[key]
    values[:, 4] = 999
    np.savez(target, **{key: values})
    reset_memory()
    assert history.window(DAY, bars=1).close[0, -1] == 10


def test_partial_reader_stops_before_corrupt_csv_but_requires_latest_day(local_only):
    for day in DAYS:
        save(local_only, day)
    (local_only / (DAYS[1] + ".csv")).write_bytes(b"not a market day")
    assert history.window(DAY, bars=4, partial=True).dates == DAYS[2:]
    assert history.panel(DAY).dates == DAYS[2:]
    with pytest.raises(history.HistoryUnavailable):
        history.window(DAY, bars=4)
    (local_only / (DAY + ".csv")).write_bytes(b"damaged")
    with pytest.raises(history.HistoryUnavailable):
        history.window(DAY, bars=4, partial=True)


def test_incomplete_numeric_cache_rebuilds_only_missing_day(local_only, monkeypatch):
    for day in DAYS:
        save(local_only, day)
    history.window(DAY, bars=4, sync=True)
    target = local_only.parent / "market-bars-v1.npz"
    with np.load(target, allow_pickle=False) as archive:
        keep = {k: archive[k] for k in archive.files if not k.startswith(DAYS[1])}
    np.savez(target, **keep)
    reset_memory()
    seen = []
    parse = history._parse

    def track(raw, day):
        seen.append(day)
        return parse(raw, day)

    monkeypatch.setattr(history, "_parse", track)
    assert history.window(DAY, bars=4, sync=True).dates == DAYS
    assert seen == [DAYS[1]]
    reset_memory()
    assert history.window(DAY, bars=4).dates == DAYS
    assert seen == [DAYS[1]]
