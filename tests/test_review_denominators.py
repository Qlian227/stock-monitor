"""复盘、报告和人工提案的样本口径。所有记录都在临时库中合成。"""

from itertools import count

import pandas as pd
import pytest

from stock_monitor import iterate, report
from stock_monitor.db import get_db
from stock_monitor.review import stats

from .review_samples import local_review, snapshot

DAY = "2026-09-08"
PRIOR = "2026-09-07"


@pytest.fixture
def add(tmp_db, monkeypatch):
    days = [d for d in local_review(monkeypatch) if d >= PRIOR][:10]
    monkeypatch.setattr(
        report,
        "_index_daily_pct",
        lambda: {d: (2.5 if i % 2 == 0 else -1.5) for i, d in enumerate(days)},
    )
    symbols = count(600000)

    def insert(
        decision,
        t5,
        excess,
        *,
        day=DAY,
        count=1,
        conf=0.6,
        board=None,
        version="v1",
        source="live",
        spread=False,
    ):
        with get_db() as db:
            for i in range(count):
                symbol = str(next(symbols))
                d = days[2 * (i % 5) + int(day == DAY)] if spread else day
                payload = snapshot(d, version, {"board_today": {"pct_change": board}})
                created = d if len(d) > 10 else d + " 16:00:00"
                cur = db.execute(
                    """INSERT INTO analyses(symbol, decision, confidence, strategy_version,
                                     price_at_decision, created_at, source, snapshot)
                                     VALUES (?, ?, ?, ?, 100, ?, ?, ?)""",
                    (symbol, decision, conf, version, created, source, payload),
                )
                db.execute(
                    """INSERT INTO decision_outcomes
                              (analysis_id, symbol, decision, base_close, t5_pct, idx_t5_pct, excess_t5_pct)
                              VALUES (?, ?, ?, 100, ?, ?, ?)""",
                    (
                        cur.lastrowid,
                        symbol,
                        decision,
                        t5,
                        t5 - excess if t5 is not None and excess is not None else None,
                        excess,
                    ),
                )

    return insert


def slices():
    return {s["name"]: s for s in report.attribution_slices()}


def changes():
    return {
        row["section"]: row["evidence"]
        for row in iterate._build_changes(report.attribution_slices())
    }


def test_future_rows_cannot_change_rates_proposals_or_gate(add):
    add("buy", 2, 1)
    add("buy", -9, -10, day="2099-01-05", count=50)
    add("avoid", 8, 6, day="2099-01-06", source="backfill")
    add("buy", -9, -10, version="mock")
    assert stats.last_observed_day("2099-01-06") == DAY
    summary = stats.strategy_stats()[0]
    assert (
        summary["n_analyses"] == summary["buy_with_t5"] == 1
        and summary["hit_rate_t5"] == 100
    )
    assert stats.version_compare()[0]["tracked"] == 1
    assert not stats.strategy_stats(source="backfill")
    assert stats.weekly_errors("2099-01-06") == []
    data = report.collect()
    assert (
        data["n_buys"] == data["n_excess"] == 1
        and data["metrics"]["avg_excess_t5"] == 1
    )
    assert slices()["大盘环境"]["b"]["n"] == 1
    gate = iterate.threshold_status("v1")
    assert gate["days_span"] == gate["tracked"] == gate["tracked_buys"] == 1
    assert not gate["ok"] and gate["tracked_eta"] is None
    assert iterate.estimate_days(20) is None


def test_unpaired_avoid_is_undecided_until_absolute_threshold_met(add):
    add("avoid", 2, None)
    add("avoid", None, 2)
    row = stats.version_compare()[0]
    assert row["tracked"] == 1 and row["miss_n"] == 0 and row["miss_rate"] is None
    avoid = slices()["avoid 错杀率"]
    assert avoid["overall"]["n"] == 0 and avoid["overall"]["miss_rate"] is None
    add("avoid", 3, None)
    add("avoid", 0, 1.5)
    add("avoid", 0, 0)
    row = stats.version_compare()[0]
    assert row["tracked"] == 4 and row["miss_n"] == 3 and row["miss_rate"] == 66.7
    avoid = slices()["avoid 错杀率"]
    assert avoid["overall"]["n"] == 3 and avoid["overall"]["miss_rate"] == 66.7
    assert avoid["unresolved"] == 1
    assert len(stats.weekly_errors(DAY)) == 2
    assert "另有 1 条" in report.render_html(report.collect())


def test_missing_benchmark_never_proves_a_rule_revision(add):
    add("avoid", 3, None, day=PRIOR, count=10, spread=True)
    add("avoid", 1, None, day=DAY, count=10, spread=True)
    assert "决策标准-大盘维度(回避)" not in changes()


def test_missing_observations_are_neither_zero_nor_failed_targets(add):
    add("buy", 2, None)
    data = report.collect()
    assert data["metrics"]["avg_excess_t5"] is None and data["n_excess"] == 0
    assert "暂无可比样本" in report.render_html(data)


@pytest.mark.parametrize("positive", [True, False])
def test_proposals_respond_only_to_the_named_group(add, positive):
    high, low = (6, -1) if positive else (-1, 6)
    add("buy", high, high, day=PRIOR, count=10, spread=True)
    add("buy", low, low, day=DAY, count=10, spread=True)
    add("avoid", high, high, conf=0.3, count=10, spread=True)
    add("avoid", low, low, conf=0.8, count=10, spread=True)
    add("hold", high, high, board=2, count=10, spread=True)
    add("hold", low, low, board=-2, count=10, spread=True)
    evidence = changes()
    expected = {
        "决策标准-大盘维度": "大盘收跌日买入命中率 0.0%",
        "输出格式-置信度(回避)": "低置信度 avoid 错杀率 100.0%",
        "决策标准-板块维度(观望)": "板块上涨日 hold 踏空率 100.0%",
    }
    for key, text in expected.items():
        assert (key in evidence) == positive
        if positive:
            assert text in evidence[key]


def test_no_calibration_from_mixed_directions_or_equal_buy_hit_rates(add):
    add("hold", 2, 1, conf=0.3, count=10, spread=True)
    add("buy", 1, 0, conf=0.6, count=10, spread=True)
    add("buy", 1, 0, conf=0.8, count=10, spread=True)
    add("avoid", -8, -9, conf=0.9, count=10, spread=True)
    assert slices()["置信度-收益单调性"]["monotonic"] is None
    assert not changes()


def test_no_market_close_attribution_before_the_decision_can_observe_it(add):
    add("buy", 2, 1, day=DAY + " 10:05:00")
    add("buy", 2, 1, day=DAY + " 15:15:00")
    market = slices()["大盘环境"]
    assert market["na"] == 1 and market["b"]["n"] == 1


def test_market_direction_requires_adjacent_confirmed_closes(tmp_db, monkeypatch):
    from stock_monitor.datasource import history

    days = [PRIOR, DAY, "2026-09-09", "2026-09-10", "2026-09-11"]
    monkeypatch.setattr(history, "closed_days", lambda: days)
    monkeypatch.setattr(history, "cutoff", lambda: days[3])
    table = pd.DataFrame({"date": [days[0], *days[2:]], "close": [100, 90, 99, 101]})
    monkeypatch.setattr(report, "_csi300_daily", lambda: table)
    assert report._index_daily_pct() == {days[3]: pytest.approx(10)}


@pytest.mark.parametrize(
    "low_wins,high_wins,generate", [(13, 10, True), (12, 10, False), (10, 13, False)]
)
def test_buy_confidence_requires_the_correct_gap_and_direction(
    add, low_wins, high_wins, generate
):
    for confidence, wins in ((0.4, low_wins), (0.8, high_wins)):
        add("buy", 1, 0, conf=confidence, count=wins, spread=True)
        add("buy", -1, -2, conf=confidence, count=20 - wins, spread=True)
    assert ("输出格式-置信度" in changes()) == generate


def test_future_in_rate_window_is_excluded_and_bounds_are_exact(add, monkeypatch):
    monkeypatch.setattr(stats, "today", lambda: "2026-09-21")
    add("hold", 1, 1, day="2026-09-07", count=20)  # 不含第 15 天。
    add("hold", 1, 1, day="2026-09-08", count=2)
    add("hold", 1, 1, day="2026-09-09", count=2)
    add("hold", 1, 1, day="2026-09-21", count=2)  # 不可能已到 T+5。
    add("hold", 1, 1, day="2026-09-22", count=20)
    assert iterate.estimate_days(10) == 5
    assert iterate.estimate_days(10, "v1") == 5
    gate = iterate.threshold_status("v1")
    assert gate["tracked"] == 24 and gate["tracked_eta"] == 13


def test_report_ignores_invalid_or_mismatched_board_evidence(add):
    add("buy", 1, 0.5, board=3, count=4)
    with get_db() as db:
        db.execute("UPDATE analyses SET snapshot='broken' WHERE id=1")
        db.execute("UPDATE analyses SET snapshot=NULL WHERE id=2")
        db.execute(
            "UPDATE analyses SET snapshot=? WHERE id=3",
            (
                snapshot(
                    DAY, stock={"board_today": {"date": "2099-02-02", "pct_change": 3}}
                ),
            ),
        )
    board = slices()["板块顺逆势"]
    assert board["na"] == 1 and board["b"]["n"] == 1
    assert report.collect()["n_buys"] == 2  # 审核信息损坏的旧记录不进归因


def test_report_distinguishes_real_time_and_replayed_samples(add):
    add("buy", 1, 1)
    add("buy", 1, None, source="backfill")
    data = report.collect()
    assert data["n_buys"] == 1 and data["n_backfill"] == 0 and data["n_excess"] == 1
    assert stats.strategy_stats(source="backfill")[0]["n_analyses"] == 1
    assert "已剔除回填" in report.render_html(data)
