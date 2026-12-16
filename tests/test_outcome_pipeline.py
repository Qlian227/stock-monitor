"""验证复盘不透支未来、不重复抓行情、不把已知结果清成空值。"""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stock_monitor import cache
from stock_monitor.datasource import history, stock
from stock_monitor.db import get_db
from stock_monitor.main import app
from stock_monitor.review import evaluator
from tests.test_review import hist_from, insert_analysis


@pytest.fixture
def batch(tmp_db, monkeypatch):
    cache.invalidate()
    calls = []

    def external(s, bars):
        calls.append(s)
        return hist_from(range(100, 125))

    monkeypatch.setattr(stock, "fetch_daily", external)
    monkeypatch.setattr(evaluator, "index_history", lambda: hist_from(range(100, 125)))
    monkeypatch.setattr(history, "closed_days", lambda: tuple(hist_from(range(25)).date))
    yield calls
    cache.invalidate()


def test_batch_fetch_one_per_symbol(batch):
    for _ in range(30):
        insert_analysis()
    for _ in range(5):
        insert_analysis(symbol="000001")
    assert evaluator.evaluate_pending() == 35
    assert sorted(batch) == ["000001", "600519"]
    assert evaluator.evaluate_pending() == 0


def test_local_split_and_halt_no_future_shift(batch, monkeypatch):
    close = np.array([[100.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0]])
    previous = np.array([[99.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0]])
    dates = tuple(hist_from(range(7)).date)
    monkeypatch.setattr(history, "cutoff", lambda: dates[-1])
    panel = SimpleNamespace(symbols=("600519",), dates=dates, close=close, previous=previous)
    monkeypatch.setattr(history, "panel", lambda: panel)
    first = insert_analysis()
    assert evaluator.evaluate_pending() == 1 and not batch
    with get_db() as db:
        row = db.execute("SELECT * FROM decision_outcomes WHERE analysis_id=?", (first,)).fetchone()
    assert (row["t1_pct"], row["t5_pct"], row["excess_t5_pct"]) == (2, 10, 5)
    close[0, 2] = np.nan
    second = insert_analysis()
    evaluator.evaluate_pending()
    with get_db() as db:
        one, two = db.execute("SELECT * FROM decision_outcomes ORDER BY analysis_id").fetchall()
    assert one["analysis_id"] == first and one["t5_pct"] == 10
    assert two["analysis_id"] == second and two["t1_pct"] == 2 and two["t5_pct"] is None
    assert not batch


def test_index_unavailable_retry_and_filled_fields_preserved(batch, monkeypatch):
    insert_analysis()
    monkeypatch.setattr(evaluator, "index_history", lambda: (_ for _ in ()).throw(ValueError("无指数")))
    evaluator.evaluate_pending()
    with get_db() as db:
        a = db.execute("SELECT * FROM decision_outcomes").fetchone()
    assert a["t20_pct"] == 20 and a["excess_t5_pct"] is None
    monkeypatch.setattr(evaluator, "index_history", lambda: hist_from(range(200, 225)))
    evaluator.evaluate_pending()
    with get_db() as db:
        b = db.execute("SELECT * FROM decision_outcomes").fetchone()
    assert b["t20_pct"] == 20 and b["excess_t5_pct"] == 2.5


def test_missing_prior_bar_and_intraday_tail(batch, monkeypatch):
    insert_analysis()
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **k: hist_from([100, 110, 120], "2026-02-01"))
    assert evaluator.evaluate_pending() == 0
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **k: hist_from([100, 110, 120]))
    monkeypatch.setattr(history, "cutoff", lambda: "2026-01-05")
    assert evaluator.evaluate_pending() == 0


def test_filter_by_source_strategy_symbol_and_page(batch):
    client = TestClient(app)
    for _ in range(42):
        insert_analysis()
    aid = insert_analysis(symbol="000001", decision="avoid", version="v2")
    with get_db() as db:
        db.execute("UPDATE analyses SET source='backfill',name='平安银行' WHERE id=?", (aid,))
    for params in (
        {"source": "backfill"},
        {"version": "v2"},
        {"q": "平安"},
        {"q": "000001"},
        {"decision": "avoid"},
    ):
        text = client.get("/analyses", params=params).text
        assert "平安银行" in text and 'href="/stock/600519"' not in text
    assert "平安银行" not in client.get("/analyses?source=live").text
    assert "平安银行" not in client.get("/analyses?page=2").text
    assert client.get("/analyses?decision=oops").status_code == 422


def test_same_start_for_split_and_intraday_decision(batch, monkeypatch):
    """原始报价 100，日收盘 110，拆股后显示 D=55。指数 D 收盘 110。"""
    insert_analysis(price=100, created_at="2026-01-05 10:20:00")
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **k: hist_from([55, 56.1, 56, 55, 55, 60.5]))
    monkeypatch.setattr(evaluator, "index_history", lambda: hist_from([110, 112.2, 112, 110, 110, 121]))
    assert evaluator.evaluate_pending() == 1
    with get_db() as db:
        row = db.execute("SELECT * FROM decision_outcomes").fetchone()
    assert (row["base_close"], row["t1_pct"], row["t5_pct"], row["excess_t5_pct"]) == (55, 2, 10, 0)

    panel = SimpleNamespace(
        symbols=("000001",),
        dates=tuple(hist_from(range(6)).date),
        close=np.array([[110.0, 56.1, 56, 55, 55, 60.5]]),
        previous=np.array([[109.0, 55, 56.1, 56, 55, 55]]),
    )
    monkeypatch.setattr(history, "panel", lambda: panel)
    insert_analysis(symbol="000001", price=100, created_at="2026-01-05 10:20:00")
    assert evaluator.evaluate_pending() == 1
    with get_db() as db:
        row = db.execute("SELECT * FROM decision_outcomes WHERE symbol='000001'").fetchone()
    assert (row["base_close"], row["t1_pct"], row["t5_pct"], row["excess_t5_pct"]) == (110, 2, 10, 0)


def test_no_independent_calendar_no_invented_next_day(batch, monkeypatch):
    monkeypatch.setattr(evaluator, "index_history", lambda: hist_from([]))
    monkeypatch.setattr(history, "closed_days", lambda: ())
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **k: hist_from(range(100, 126)).drop(1))
    insert_analysis()
    assert evaluator.evaluate_pending() == 0
    monkeypatch.setattr(history, "closed_days", lambda: tuple(hist_from(range(25)).date))
    assert evaluator.evaluate_pending() == 0


def test_extend_short_local_panel_only_when_target_is_available(batch, monkeypatch):
    panel = SimpleNamespace(
        symbols=("600519",),
        dates=tuple(hist_from(range(2)).date),
        close=np.array([[100.0, 101.0]]),
        previous=np.array([[99.0, 100.0]]),
    )
    monkeypatch.setattr(history, "panel", lambda: panel)
    insert_analysis()
    assert evaluator.evaluate_pending() == 1
    assert batch == ["600519"]
    with get_db() as db:
        row = db.execute("SELECT * FROM decision_outcomes").fetchone()
    assert row["t20_pct"] == 20 and row["t5_pct"] == 5


def test_ancient_decisions_do_not_generate_impossible_network_requests(batch):
    insert_analysis(created_at="2021-01-05 15:15:00")
    assert evaluator.evaluate_pending() == 0
    assert not batch


def _record(day, change, source="live", version="v1"):
    aid = insert_analysis(created_at=day + " 10:15:00", version=version)
    with get_db() as db:
        db.execute("UPDATE analyses SET source=? WHERE id=?", (source, aid))
        if change is not None:
            db.execute(
                """INSERT INTO decision_outcomes
                (analysis_id,symbol,decision,base_close,t5_pct,excess_t5_pct)
                VALUES (?,'600519','buy',100,?,?)""",
                (aid, change, change - 1),
            )
    return aid


def test_mature_weeks_are_separate_by_source_and_have_an_upper_bound(batch):
    from stock_monitor.review import stats

    _record("2026-02-02", 4)
    _record("2026-02-05", -2)
    losing = _record("2026-02-09", -3)
    _record("2026-02-16", None)
    _record("2026-02-18", 8, "backfill", "v2")
    _record("2026-02-25", -6, "live", "mock")
    _record("2027-03-01", -7)
    assert stats.last_observed_day("2026-02-25", source="live") == "2026-02-09"
    assert stats.last_observed_day("2026-02-25", source="backfill") == "2026-02-18"
    weeks = stats.weekly_compare("2026-02-09", source="live")
    assert weeks["this"]["n"] == 1 and weeks["this"]["hit_rate"] == 0
    assert weeks["prev"]["n"] == 1 and weeks["prev"]["hit_rate"] == 100
    assert [r["id"] for r in stats.weekly_errors("2026-02-09", source="live")] == [losing]
    assert [r["version"] for r in stats.version_compare(source="live")] == ["v1"]
    assert stats.strategy_stats(source="backfill")[0]["n_analyses"] == 1
    client = TestClient(app)
    html = client.get("/review?source=backfill").text
    assert "2026-02-18" in html and f'href="/analysis/{losing}"' not in html and "2026-02-25" not in html
    assert client.get("/review?source=oops").status_code == 422


def test_alerts_compare_two_observable_weeks_and_ignore_future_and_backfills(batch):
    from stock_monitor import alerts

    for i in range(3):
        _record(f"2026-02-0{2 + i}", 5)
        _record(f"2026-02-{9 + i:02}", -3)
        _record(f"2026-02-{16 + i}", 6, "backfill")
        _record("2026-03-22", 3)
    fired = alerts.check_hit_rate_drop("2026-02-19")
    assert len(fired) == 1 and "100 个百分点" in fired[0] and "2026-02-11" in fired[0]
    assert not alerts.check_hit_rate_drop("2026-03-11")


def test_backfill_never_moves_start_to_previous_session(batch, monkeypatch):
    # 已知周二产生回填判断，但本地日历和指数恰好都没有周二这一行。
    dates = hist_from(range(100, 125)).drop(1)
    monkeypatch.setattr(evaluator, "index_history", lambda: dates)
    monkeypatch.setattr(history, "closed_days", lambda: tuple(dates.date))
    _record("2026-01-06", None, "backfill")
    assert evaluator.evaluate_pending() == 0
    assert not batch


def test_evening_job_only_updates_observations(batch, monkeypatch):
    from stock_monitor import scheduler, analyzer

    calls = []
    monkeypatch.setattr(scheduler.trading_days, "is_trade_date", lambda *_: False)
    monkeypatch.setattr(
        scheduler.jobs, "submit", lambda name, fn, **opts: calls.append((name, fn, opts)) or "job"
    )
    monkeypatch.setattr(analyzer, "analyze", lambda *a, **kw: pytest.fail("日线补齐不能发起付费分析"))
    scheduler.review_after_sync()
    assert not calls
    monkeypatch.setattr(scheduler.trading_days, "is_trade_date", lambda *_: True)
    scheduler.review_after_sync()
    assert len(calls) == 1 and calls[0][2]["resources"] == ("quote",)
    insert_analysis()
    assert "新增或补齐 1 条决策" in calls[0][1]()


@pytest.mark.parametrize(
    ("missing", "day", "expect"),
    [
        (1, "2026-01-05", None),
        (1, "2026-01-06", None),
        (2, "2026-01-05", 3.0),
    ],
)
def test_unknown_exchange_day_in_equity_prices_never_shifts_return(batch, monkeypatch, missing, day, expect):
    """个股多出一交易日，意味着独立日历有缺口；冲突之后不能错位取价。"""
    equity = hist_from([100, 103, 97, 98, 98, 104, 95])
    index = hist_from([300, 301, 302, 303, 304, 305, 306]).drop(missing)
    monkeypatch.setattr(history, "closed_days", lambda: ())
    monkeypatch.setattr(evaluator, "index_history", lambda: index)
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **k: equity)
    insert_analysis(created_at=day + " 10:33:00")
    evaluator.evaluate_pending()
    with get_db() as db:
        row = db.execute("select * from decision_outcomes").fetchone()
    if expect is None:
        assert row is None
    else:
        assert row["t1_pct"] == expect
        assert row["t5_pct"] is None and row["excess_t5_pct"] is None


def test_independent_days_fill_index_hole_without_changing_horizon(batch, monkeypatch):
    equity = hist_from([100, 103, 97, 98, 98, 104, 95])
    index = hist_from([300, 301, 302, 303, 304, 305, 306]).drop(1)
    monkeypatch.setattr(evaluator, "index_history", lambda: index)
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **k: equity)
    insert_analysis()
    assert evaluator.evaluate_pending() == 1
    with get_db() as db:
        row = db.execute("select * from decision_outcomes").fetchone()
    assert (row["t1_pct"], row["t5_pct"], row["idx_t5_pct"]) == (3, 4, 1.67)


def test_index_hole_can_fill_without_refetching_a_verified_stock(batch, monkeypatch):
    """个股已经完整，沪深300后到时不要重新依赖外部个股源。"""
    aid = insert_analysis()
    with get_db() as db:
        db.execute(
            """insert into decision_outcomes
           (analysis_id,symbol,decision,base_close,t1_pct,t5_pct,t20_pct)
           values(?, '600519','buy',100,1,2,3)""",
            (aid,),
        )
    assert evaluator.evaluate_pending() == 1
    with get_db() as db:
        row = db.execute("select * from decision_outcomes").fetchone()
    assert not batch
    assert (row["t5_pct"], row["idx_t5_pct"], row["excess_t5_pct"]) == (2, 5, -3)
    assert evaluator.evaluate_pending() == 0


def test_partial_horizon_does_not_erase_any_valid_excess(batch, monkeypatch):
    aid = insert_analysis()
    with get_db() as db:
        db.execute(
            """insert into decision_outcomes
           (analysis_id,symbol,decision,base_close,t1_pct,t5_pct,excess_t5_pct)
           values(?, '600519','buy',100,1,2,1)""",
            (aid,),
        )
    monkeypatch.setattr(evaluator, "index_history", lambda: (_ for _ in ()).throw(OSError("timeout")))
    assert evaluator.evaluate_pending() == 1
    with get_db() as db:
        row = db.execute("select * from decision_outcomes").fetchone()
    assert (row["t5_pct"], row["t20_pct"], row["excess_t5_pct"]) == (2, 20, 1)
    assert row["idx_t5_pct"] is None


def test_recovered_external_feeds_confirm_benchmark_without_local_days(batch, monkeypatch):
    aid = insert_analysis()
    with get_db() as db:
        db.execute(
            """insert into decision_outcomes
           (analysis_id,symbol,decision,base_close,t1_pct,t5_pct,t20_pct)
           values(?, '600519','buy',100,1,5,20)""",
            (aid,),
        )
    monkeypatch.setattr(history, "closed_days", lambda: ())
    monkeypatch.setattr(evaluator, "index_history", lambda: hist_from(range(200, 225)).drop(1))
    assert evaluator.evaluate_pending() == 0
    monkeypatch.setattr(evaluator, "index_history", lambda: hist_from(range(200, 225)))
    assert evaluator.evaluate_pending() == 1
    with get_db() as db:
        row = db.execute("select * from decision_outcomes").fetchone()
    assert row["idx_t5_pct"] == 2.5 and row["excess_t5_pct"] == 2.5
