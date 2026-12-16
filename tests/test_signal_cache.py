"""已收盘历史验证只绑定公共日线和规则，不写入用户配置或自选。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os

import httpx
import pandas as pd
import pytest

from stock_monitor import cache, instruments
from stock_monitor.datasource import history
from stock_monitor.review import signals
from stock_monitor.web import signal_routes


DAYS = tuple(pd.bdate_range(end="2026-12-11", periods=32).strftime("%Y-%m-%d"))


class Clock(datetime):
    @classmethod
    def now(cls, tz):
        return cls(2026, 12, 11, 17, tzinfo=tz)


def csv_data(i, trigger=True):
    day = DAYS[i].replace("-", "")
    c, p = (12 if i >= 21 else 10), (12 if i >= 22 else 10)
    v = 200 if trigger and i == 21 else 100
    return (
        "symbol,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount\n"
        f"600001.SH,{day},{c},{c},{c},{c},{p},,,{v},{c * v // 10}\n"
        f"600002.SH,{day},10,10,10,10,10,,,100,100\n"
    ).encode()


def blocked(*args, **kwargs):
    pytest.fail("不应访问此资源")


@pytest.fixture(autouse=True)
def root(tmp_db, monkeypatch):
    cache.invalidate()
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)
    monkeypatch.setattr(history, "datetime", Clock)
    monkeypatch.setattr(history, "_MIN_SYMBOLS", 2)
    folder = tmp_db.parent / "market-days"
    folder.mkdir()
    (tmp_db.parent / "close-dates.json").write_text(json.dumps(DAYS))
    for i, day in enumerate(DAYS):
        (folder / (day + ".csv")).write_bytes(csv_data(i))
    yield tmp_db.parent
    cache.invalidate()


def test_precompute_matches_full_study_and_disk_hit_has_no_background_wait(root, monkeypatch):
    expected = signals.study(history.panel())
    assert expected["modes"]["breakout"]["events"] == 1
    monkeypatch.setattr(instruments, "name", blocked)
    cache.store("watchlist:private", 60, {"name": "仅用户可见", "api_key": "测试密钥"})
    assert signals.precompute() == expected
    path = root / "signal-study.json"
    raw = path.read_text()
    assert not any(word in raw for word in ('"name"', "测试密钥", "api_key", "仅用户可见", "decision"))
    stamp = path.stat().st_mtime_ns
    cache.invalidate()
    monkeypatch.setattr(signals, "study", blocked)
    monkeypatch.setattr(history, "panel", blocked)
    monkeypatch.setattr(signal_routes.live, "read", blocked)
    assert signal_routes.study() == (expected, "ready")
    assert signals.precompute() == expected
    assert path.stat().st_mtime_ns == stamp


def test_same_size_source_edit_restored_mtime_and_atomic_replacement(root, monkeypatch):
    before = signals.precompute()
    original, _ = signals.current()
    path = root / "market-days" / (DAYS[21] + ".csv")
    stamp = path.stat()
    path.write_bytes(csv_data(21, False))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert path.stat().st_size == stamp.st_size
    key, result = signals.current()
    assert key != original and result is None
    monkeypatch.setattr(signal_routes.live, "read", lambda k, fn: (None, "loading"))
    assert signal_routes.study() == (None, "loading")
    after = signals.precompute()
    assert after["modes"]["breakout"]["events"] == 0 and before != after
    temp = root / "replacement.csv"
    temp.write_bytes(csv_data(21))
    temp.replace(path)
    assert signals.current()[1] is None
    assert signals.precompute() == before


def test_algorithm_changes_invalidate_disk_and_memory(root, monkeypatch):
    first = signals.precompute()
    old_key, _ = signals.current()
    monkeypatch.setattr(signals, "_DEFINITION", "updated-logic")
    key, result = signals.current()
    assert key != old_key and result is None
    assert signals.precompute() == first


def test_short_contiguous_history_never_shows_previous_long_study(root, monkeypatch):
    signals.precompute()
    (root / "market-days" / (DAYS[-22] + ".csv")).unlink()
    assert history.status()["done"] == 31
    monkeypatch.setattr(signals, "study", blocked)
    monkeypatch.setattr(signal_routes.live, "read", blocked)
    assert signals.precompute() is None
    assert signal_routes.study() == (None, "short")


def test_partial_history_uses_actual_dates_without_filling_gap(root):
    (root / "market-days" / (DAYS[-24] + ".csv")).unlink()
    result = signals.precompute()
    assert result["start"] == DAYS[-23] and result["bars"] == 23 and result["end"] == DAYS[-1]
    assert result == signals.study(history.panel())


@pytest.mark.parametrize("corrupt", [b"broken file", b"{}", b"[]", None])
def test_corrupt_result_is_not_served_and_can_be_rebuilt(root, corrupt):
    first = signals.precompute()
    path = root / "signal-study.json"
    if corrupt is None:
        payload = json.loads(path.read_bytes())
        payload["data"]["bars"] = 1000000
        corrupt = json.dumps(payload).encode()
    path.write_bytes(corrupt)
    cache.invalidate()
    assert signals.current()[1] is None
    assert signals.precompute() == first
    cache.invalidate()
    assert signals.current()[1] == first


def test_two_callers_do_not_repeat_calculation_or_publish_changed_input(root, monkeypatch):
    calls = []
    study = signals.study

    def mutating(panel):
        calls.append(1)
        if len(calls) == 1:
            (root / "market-days" / (DAYS[21] + ".csv")).write_bytes(csv_data(21, False))
        return study(panel)

    monkeypatch.setattr(signals, "study", mutating)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: signals.precompute(), range(6)))
    assert len(calls) == 2
    assert all(r["modes"]["breakout"]["events"] == 0 for r in results)
    assert all(r == study(history.panel()) for r in results)


def test_write_failure_keeps_old_file_and_new_in_memory(root, monkeypatch):
    signals.precompute()
    path = root / "signal-study.json"
    saved = path.read_bytes()
    (root / "market-days" / (DAYS[21] + ".csv")).write_bytes(csv_data(21, False))

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(signals.local, "write_json", fail)
    result = signals.precompute()
    assert result["modes"]["breakout"]["events"] == 0
    assert path.read_bytes() == saved
    assert signal_routes.study() == (result, "ready")


def test_same_inputs_never_expire_by_wall_clock(root, monkeypatch):
    result = signals.precompute()
    now = cache.time.monotonic()
    monkeypatch.setattr(cache.time, "monotonic", lambda: now + 24 * 3600)
    monkeypatch.setattr(signals, "study", blocked)
    monkeypatch.setattr(signals, "_path", blocked)
    assert signals.precompute() == result
    assert signal_routes.study() == (result, "ready")
