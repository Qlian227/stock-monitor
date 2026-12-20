from datetime import date, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stock_monitor import streaks
from stock_monitor.datasource import history
from stock_monitor.main import app


def panel(changes, code="600001"):
    """每组给出独立的参考昨收和收盘，允许中间缺日。"""
    previous, close = np.array([(10, 10)] * 5 + changes, dtype=float).T
    close, previous = close[None, :], previous[None, :]
    monday = date(2026, 10, 12)
    dates = tuple((monday + timedelta(days=i + 2 * (i // 5))).isoformat() for i in range(close.size))
    return history.Panel(
        dates,
        (code,),
        close,
        close.copy(),
        close.copy(),
        close,
        np.ones_like(close),
        np.ones_like(close),
        previous,
        (close / previous - 1) * 100,
    )


def counts(p):
    return tuple(int(v[0]) for v in streaks.measure(p)[0].values())


@pytest.mark.parametrize("gap", [(11, 11), (11, 10), (np.nan, np.nan), (np.nan, 11)])
def test_never_skip_interruptions(gap):
    p = panel([(10, 11), gap, (10, 11), (11, 12.1)])
    assert counts(p) == (2, 0, 2, 0)
    p.volume[0, -2] = 0
    assert counts(p) == (1, 0, 1, 0)
    p.volume[0, -1] = 0
    assert counts(p) == (0, 0, 0, 0)


def test_resumption_starts_new_run():
    p = panel(
        [(10, 8), (np.nan, np.nan), (14.29, 11.43), (11.43, 9.14), (9.14, 7.31), (7.31, 5.85)], "688130"
    )
    assert counts(p) == (0, 4, 0, 4)


@pytest.mark.parametrize(
    "code,price,expected",
    [
        ("000001", 11.06, (1, 0, 1, 0)),
        ("600001", 9.05, (0, 1, 0, 1)),
        ("300001", 11.06, (1, 0, 0, 0)),
        ("688001", 12.06, (1, 0, 1, 0)),
        ("301001", 8.04, (0, 1, 0, 1)),
    ],
)
def test_tick_round_half_up(code, price, expected):
    assert counts(panel([(10.05, price)], code)) == expected


def test_touch_is_not_a_close_and_first_five_days_not_limit():
    p = panel([(10, 10.99)])
    p.high[0, -1] = 11
    assert counts(p) == (1, 0, 0, 0)
    p = panel([(10, 11)] * 2)
    p.close[0, :2] = np.nan
    assert counts(p) == (2, 0, 0, 0)
    p = panel([(10, 11)])
    p.high[0, -1] = 11.01
    assert counts(p) == (1, 0, 0, 0)


def test_page_uses_reference_price_and_preserves_query(tmp_db, monkeypatch):
    p = panel([(10, 11), (8, 8.8)])
    monkeypatch.setattr(history, "closed_days", lambda: list(p.dates))
    monkeypatch.setattr(history, "panel", lambda day: p)
    monkeypatch.setattr(streaks, "_names", lambda p: {0: ("测试", "行业")})
    client = TestClient(app)
    path = "/radar/streaks"
    result = client.get(path, params={"q": "测试", "days": 2, "kind": "limit_up"})
    assert result.status_code == 200
    assert "+21.00%" in result.text and "/stock/600001" in result.text
    assert "8.00 → 8.80" in result.text and "days=2" in result.text
    assert "没有符合" in client.get(path + "?days=2&q=其他").text
    for query in ("days=1", "days=61", "days=3.5", "kind=oops", "page=0"):
        assert client.get(path + "?" + query).status_code == 422


def test_missing_calendar_or_bar_never_silently_falls_back(tmp_db, monkeypatch):
    client = TestClient(app)
    assert "尚无已确认" in client.get("/radar/streaks").text
    monkeypatch.setattr(history, "closed_days", lambda: ["2026-10-12", "2026-10-13"])

    def missing(day):
        assert day == "2026-10-13"
        raise history.HistoryUnavailable("最新日线缺失")

    monkeypatch.setattr(history, "panel", missing)
    assert "最新日线缺失" in client.get("/radar/streaks").text


def test_full_history_is_capped_and_only_current_tail_counts():
    p = panel([(10, 11)] * 65)
    assert counts(p) == (60, 0, 60, 0)
    p.close[0, -1] = 10
    assert counts(p) == (0, 0, 0, 0)


def test_calendar_omission_with_existing_file_rejected(tmp_db, monkeypatch):
    p = panel([(10, 11)] * 3)
    monkeypatch.setattr(history, "closed_days", lambda: [*p.dates[:-2], p.dates[-1]])
    monkeypatch.setattr(history, "panel", lambda day: p)
    with pytest.raises(history.HistoryUnavailable, match="不一致"):
        streaks.report("up", 2, "", 1)
    monkeypatch.setattr(history, "closed_days", lambda: list(p.dates))
    folder = tmp_db.parent / "market-days"
    folder.mkdir(exist_ok=True)
    (folder / "2026-10-22.csv").touch()
    monkeypatch.setattr(history, "cutoff", lambda: "2026-10-22")
    with pytest.raises(history.HistoryUnavailable, match="日历以外"):
        streaks.report("up", 2, "", 1)
