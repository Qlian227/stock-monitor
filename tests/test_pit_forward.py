"""收盘后封存，未来行情只能在完整到期后追加。成交额用源文件穿透核对。"""

import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stock_monitor import backfill
from stock_monitor.datasource import history, local
from stock_monitor.forecast import run
from stock_monitor.pit import design, forward, labels, margin_path
from stock_monitor.pit.library import IntegrityError


def _stamp(day, hour, minute=0):
    return datetime.fromisoformat(day).replace(hour=hour, minute=minute, tzinfo=local.CN)


def test_forward_window_and_time_zone():
    d = "2025-08-25"
    window = {"days": [d], "forward": design.forward_stamp(d, _stamp(d, 16))}
    assert forward.sealed_time(window, _stamp("2025-08-26", 9, 14).isoformat())
    for at in [_stamp(d, 15, 59), _stamp("2025-08-26", 9, 15), _stamp(d, 19).replace(tzinfo=None)]:
        with pytest.raises(ValueError):
            design.forward_stamp(d, at)
    window["forward"] = _stamp(d, 20).isoformat()
    with pytest.raises(IntegrityError):
        forward.sealed_time(window, _stamp(d, 19).isoformat())


def test_no_partial_or_spliced_days():
    days = pd.bdate_range("2025-07-01", periods=44).strftime("%Y-%m-%d").tolist()
    plan = dict(days=days[:24], rows=[dict(n=5), dict(n=20)])
    assert forward.day_list(days, plan, days[-1]) == days[-20:]
    for seq in (days[:-1], days[:19] + days[20:], days[1:] + days[-1:], days[:-1] + ["2031-01-02"]):
        with pytest.raises(ValueError):
            forward.day_list(seq, plan, days[-1])
    with pytest.raises(ValueError):
        labels._prices(None, dict(plan, forward="time"), "abc")
    with pytest.raises(ValueError):
        labels._prices(None, plan, "abc", "forged")


def daily(stamp):
    date = stamp.replace("-", "")
    return (
        "symbol,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount\n"
        f"002472.SZ,{date},20,21,19,20,20,0,0,1000,2000.00123\n"
    ).encode()


def test_cents_with_real_parser(monkeypatch):
    monkeypatch.setattr(history, "_MIN_SYMBOLS", 1)
    d = "2025-08-25"
    codes, values = history._parse(daily(d), d)
    assert codes[0] == 2472
    panel = SimpleNamespace(
        amount=np.array([[values[0, 5]]]),
        volume=np.array([[values[0, 4]]]),
        low=np.array([[19]]),
        high=np.array([[21]]),
    )
    assert margin_path.turnover_fen(panel, 0, 0) == 200000123
    for bad in (np.nan, 2, 2_000_000_000):
        panel.amount[0, 0] = bad
        with pytest.raises(ValueError):
            margin_path.turnover_fen(panel, 0, 0)


def test_append_only_independent_calendar_and_20d(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_MIN_SYMBOLS", 1)
    days = pd.bdate_range("2025-07-01", periods=43).strftime("%Y-%m-%d").tolist()
    anchor = days[22]
    src = tmp_path / "pinned"
    proposal = tmp_path / "forward"
    extension = tmp_path / "update"
    proposal.mkdir()
    for root in (src, extension):
        (root / "market-days").mkdir(parents=True)
    monkeypatch.setattr(local, "market_dir", lambda: src)
    for r, dates in [(src, days[:23]), (extension, days)]:
        (r / "close-dates.json").write_text(json.dumps(dates))
        for d in dates:
            (r / "market-days" / (d + ".csv")).write_bytes(daily(d))
    for key in backfill.BACKFILL_INDICES:
        pd.DataFrame(dict(date=days, close=range(100, 143))).to_csv(
            extension / ("idx-" + key + ".csv"), index=False
        )
    pd.DataFrame(dict(date=days[:23], close=range(100, 123))).to_csv(proposal / "bench.csv", index=False)
    # 模拟未按期到达的样本与日历错位，不触发任何网络调用。
    root = extension / "idx-沪深300.csv"
    original = root.read_bytes()
    plan = dict(
        days=days[:23],
        rows=[dict(n=20)],
        prices={d: run.digest(daily(d)) for d in days[:23]},
        benchmark=run.digest((proposal / "bench.csv").read_bytes()),
        forward=design.forward_stamp(anchor, _stamp(anchor, 18)),
    )
    pd.DataFrame(dict(date=days, close=range(101, 144))).to_csv(root, index=False)
    with pytest.raises(IntegrityError):
        forward._read(proposal, plan, extension, extension)
    pd.DataFrame(
        dict(date=days[:29] + days[30:], close=list(range(100, 129)) + list(range(130, 143)))
    ).to_csv(root, index=False)
    with pytest.raises(IntegrityError):
        forward._read(proposal, plan, extension, extension)
    root.write_bytes(original)
    sealed = "a" * 64
    body = forward._read(proposal, plan, extension, extension)
    out = proposal / "maturity"
    out.mkdir()
    for k, data in body.items():
        (out / k).write_bytes(data)
    expected = run.save(
        out / "index.json", dict(sealed=sealed, files={k: run.digest(v) for k, v in body.items()})
    )
    panel, bench = labels._prices(proposal, plan, sealed, expected)
    assert list(panel.dates) == days and list(bench.index) == days
    assert design.load_panel(proposal, plan).dates[-1] == anchor
    assert len(list((src / "market-days").glob("*.csv"))) == 23
    with pytest.raises(IntegrityError):
        labels._prices(proposal, plan, "b" * 64, expected)
    (out / (days[-1] + ".csv")).write_bytes(daily(anchor))
    with pytest.raises(IntegrityError):
        labels._prices(proposal, plan, sealed, expected)
