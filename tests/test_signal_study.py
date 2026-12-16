"""历史验证以当日可见行情为准，后来的停牌、复牌和除权不能改写当日触发。"""
import json
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from stock_monitor.review.signals import study


def market(days, stocks=1):
    shape = (stocks, days)
    return SimpleNamespace(
        dates=tuple((date(2026, 1, 1) + timedelta(days=i)).isoformat() for i in range(days)),
        symbols=tuple(f"{600000+i}" for i in range(stocks)),
        close=np.full(shape, 10.), volume=np.full(shape, 100.), previous=np.full(shape, 10.))


def with_previous(panel):
    panel.previous[:, 1:] = panel.close[:, :-1]
    return panel


@pytest.mark.parametrize("days", [0, 1, 20, 21])
def test_no_signal_without_previous_complete_window(days):
    p = market(days)
    if days:
        p.close[0, -1] = 15
        p.volume[0, -1] = 300
    result = study(p)
    assert result["bars"] == days
    assert result["first_signal_day"] is None
    for mode in result["modes"].values():
        assert mode["events"] == 0
        for h in ("1", "5", "20"):
            metrics = mode["metrics"][h]
            assert metrics["n"] == metrics["pending"] == metrics["missing"] == metrics["days"] == 0
            assert metrics["mean"] is metrics["win_rate"] is metrics["p10"] is None
    json.dumps(result, allow_nan=False)


def test_event_requires_reset_initial_day_not_counted_and_missing_exit_distinct():
    p = market(43, 4)
    p.close[0, 20:25] = [11, 12, 11, 13, 14]
    p.volume[0, 20:25] = [150, 180, 100, 250, 400]
    p.close[1, 21:25] = [12, 13, 11, 14]
    p.volume[1, 21:25] = [200, 220, 100, 350]
    p.close[2, 21:23] = [12, np.nan]
    p.volume[2, 21] = 200
    p.close[3, 42] = 11
    p.volume[3, 42] = 200
    with_previous(p)
    p.close.flags.writeable = p.previous.flags.writeable = p.volume.flags.writeable = False

    result = study(p)
    assert result["first_signal_day"] == p.dates[21]
    mode = result["modes"]["breakout"]
    assert mode["events"] == 5
    assert mode["active_days"] == 4
    assert [(d["day"], d["events"]) for d in mode["daily"]] == [
        (p.dates[42], 1), (p.dates[24], 1), (p.dates[23], 1), (p.dates[21], 2)]
    one = mode["metrics"]["1"]
    assert (one["n"], one["pending"], one["missing"], one["days"]) == (3, 1, 1, 3)
    assert (one["win_days"], one["loss_days"], one["flat_days"]) == (2, 1, 0)
    cohort = mode["daily"][-1]["metrics"]["1"]
    assert cohort["benchmark"] == pytest.approx(0, abs=1e-8)
    assert cohort["mean"] == pytest.approx(100 / 12)
    assert cohort["excess"] == pytest.approx(100 / 12)
    assert cohort["win_rate"] == 100
    assert (cohort["missing"], cohort["pending"]) == (1, 0)
    for metrics in mode["metrics"].values():
        assert mode["events"] == metrics["n"] + metrics["pending"] + metrics["missing"]
    assert (mode["metrics"]["20"]["n"], mode["metrics"]["20"]["missing"],
            mode["metrics"]["20"]["pending"]) == (1, 1, 3)
    assert mode["examples"][0]["symbol"] == p.symbols[3]
    assert all(v is None for v in mode["examples"][0]["returns"].values())
    assert mode["examples"][0]["status"]["1"] == "pending"
    json.dumps(result, allow_nan=False)


def test_dividend_handling_on_both_sides_and_no_future_leakage():
    p = market(44, 2)
    p.close[0, 21] = 12
    p.volume[0, 21] = 200
    p.close[0, 22:] = 6.6
    # 另一股票也除权，原始价腰斩，复权后保持不变，不构成冲高回撤。
    p.close[1, 20] = 14
    p.close[1, 21:] = 7
    with_previous(p)
    p.previous[0, 22] = 6
    p.previous[1, 21] = 7
    modes = study(p)["modes"]
    assert modes["swing"]["events"] == 0
    event = modes["breakout"]
    assert event["events"] == 1 and event["daily"][0]["day"] == p.dates[21]
    for _, m in event["metrics"].items():
        assert m["mean"] == pytest.approx(10) and m["excess"] == pytest.approx(5)
    p.close[0, 24] = np.nan  # 信号发生后停牌一天
    later = study(p)["modes"]["breakout"]
    assert later["events"] == event["events"]
    assert later["daily"][0]["day"] == event["daily"][0]["day"]
    assert later["metrics"]["1"] == event["metrics"]["1"]
    assert later["metrics"]["5"]["missing"] == later["metrics"]["20"]["missing"] == 1
    assert later["metrics"]["20"]["mean"] is None


def test_flat_return_is_not_a_win_and_percentiles_are_per_event():
    p = market(23, 4)
    p.close[:3, 21] = 11
    p.volume[:3, 21] = 200
    p.close[:3, 22] = [9.9, 11, 13.2]
    mode = study(with_previous(p))["modes"]["breakout"]
    m = mode["metrics"]["1"]
    assert m["n"] == 3 and m["days"] == m["win_days"] == 1
    assert m["win_rate"] == pytest.approx(100 / 3)
    assert m["mean"] == pytest.approx(10 / 3)
    assert m["median"] == pytest.approx(0)
    assert m["excess"] == pytest.approx(10 / 3 - 2.5)
    assert m["p10"] == pytest.approx(-8)


def test_reentry_after_incomplete_history_does_not_count_as_first_crossing():
    p = market(50)
    p.volume[0, 22] = 0
    p.close[0, 43:47] = [12, 13, 11, 14]
    p.volume[0, 43:47] = [200, 250, 100, 300]
    mode = study(with_previous(p))["modes"]["breakout"]
    assert [d["day"] for d in mode["daily"]] == [p.dates[46]]


def test_new_entries_for_each_rule_are_independent():
    p = market(29)
    p.close[0, 19:] = [15, 14.5, 11, 11.3, 11.5, 11.6, 11.8, 12, 12.2, 12.4]
    p.volume[0, 22:] = 60
    modes = study(with_previous(p))["modes"]
    assert [d["day"] for d in modes["swing"]["daily"]] == [p.dates[21]]
    assert [d["day"] for d in modes["shrink"]["daily"]] == [p.dates[24]]
    assert [d["day"] for d in modes["stable"]["daily"]] == [p.dates[25]]


def test_unsorted_or_inconsistent_panel_fails_explicitly():
    p = market(22)
    p.dates = p.dates[::-1]
    with pytest.raises(ValueError):
        study(p)
    p.dates = p.dates[::-1]
    p.volume = p.volume[:, :-1]
    with pytest.raises(ValueError):
        study(p)
