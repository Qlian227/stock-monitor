"""仅临时库、合成记录及本地日历。"""

import json

import pandas as pd
import pytest

from stock_monitor import iterate, report
from stock_monitor.db import get_db
from stock_monitor.review import diagnostics, stats

DAYS = pd.bdate_range("2026-01-05", periods=45).strftime("%Y-%m-%d").tolist()


@pytest.fixture
def put(tmp_db, monkeypatch):
    monkeypatch.setattr(stats, "today", lambda: DAYS[-1])
    monkeypatch.setattr(stats.history, "closed_days", lambda: DAYS)
    monkeypatch.setattr(stats.history, "cutoff", lambda: DAYS[-1])
    monkeypatch.setattr(stats, "model_identity", lambda: ("a", {"v1": "h", "v2": "q"}))
    monkeypatch.setattr(stats, "index_prices", lambda: {d: 100 + i for i, d in enumerate(DAYS)})

    def insert(
        symbol="600000",
        day=0,
        decision="buy",
        t5=8,
        source="live",
        version="v1",
        conf=0.8,
        audit=True,
        **changes,
    ):
        when = DAYS[day] if isinstance(day, int) else day
        info = {
            "model": "a",
            "asof": when,
            "quality": "verified",
            "prompt_hash": "q" if version == "v2" else "h",
            **changes,
        }
        with get_db() as db:
            row = db.execute(
                """INSERT INTO analyses(symbol,decision,confidence,strategy_version,
                price_at_decision,created_at,source,snapshot) VALUES (?,?,?,?,100,?,?,?)""",
                (
                    symbol,
                    decision,
                    conf,
                    version,
                    when + " 16:00:00",
                    source,
                    json.dumps({"audit": info} if audit else {}),
                ),
            )
            db.execute(
                """INSERT INTO decision_outcomes
                (analysis_id,symbol,decision,base_close,t1_pct,t5_pct,t20_pct,idx_t5_pct,excess_t5_pct)
                VALUES (?,?,?,100,1,?,-8,5,99)""",
                (row.lastrowid, symbol, decision, t5),
            )

    return insert


def test_first_decision_before_outcomes_and_sources(put):
    put(t5=None)
    put(t5=10)
    put(t5=-2, source="backfill")
    put(version="mock")
    put(day="2099-01-01")
    row = stats.strategy_stats()[0]
    assert row["n_analyses"] == 1 and not row["n_tracked"]
    assert stats.strategy_stats(source="backfill")[0]["avg_buy_t5"] == -2
    assert diagnostics.summary()["duplicates"] == 1
    assert report.collect()["n_buys"] == 0


def test_unverified_legacy_replayed_and_immature_never_unlock(put):
    for i in range(55):
        put(str(i), day=i % 30, audit=False)
    put(model="other")
    put(day=1, prompt_hash="old")
    put(day=2, quality="bad")
    put(day=3, asof=DAYS[4])
    put(day=4, source="backfill")
    put(day=-2)
    assert not iterate.threshold_status("v1")["tracked"]
    assert not iterate.generate_proposal("v1")["ok"]
    assert not report.attribution_slices("v1")


def test_signed_metrics_and_day_weight_pair(put):
    put(t5=10)
    put("600001", t5=8)
    put("600002", decision="avoid", t5=-1)
    put(day=1, t5=2)
    put("600001", day=1, decision="avoid", t5=2)
    put(day=2, t5=100, decision="hold")
    d = diagnostics.summary()
    assert d["same_day"][0]["spread"] == 5
    assert d["same_day"][0]["days"] == 2
    assert stats.version_compare()[0]["conf_buckets"][2]["n"] == 3
    assert {x["horizon"] for x in d["horizons"]} == {1, 5, 20}
    assert (
        next(x for x in d["horizons"] if x["decision"] == "buy" and x["horizon"] == 5)["avg_excess"] == 1.67
    )


def test_need_diverse_days_and_mature_count(put):
    for i in range(50):
        put(str(i))
    assert not iterate.threshold_status("v1")["ok"]
    for day in range(1, 20):
        put(day=day)
    assert iterate.threshold_status("v1")["ok"]


def test_predictive_outlook_is_not_an_action_proxy(put):
    from jinja2 import Environment, FileSystemLoader, StrictUndefined

    env = Environment(
        loader=FileSystemLoader("src/stock_monitor/web/templates"),
        undefined=StrictUndefined,
        autoescape=True,
    )
    from stock_monitor import styles
    env.globals.update(styles=styles)
    tpl = env.get_template("_diagnostics.html")
    assert "样本核验" in tpl.render(diagnostics=diagnostics.summary())
    put(outlook={"1": "up", "5": "down", "20": "unclear"})
    put("600001", decision="avoid", outlook={"1": "down", "5": "up", "20": "down"})
    put("600002", t5=None, outlook={"5": "up"})
    put("600003", audit=False)
    data = diagnostics.summary()
    i, j, k = data["outlook"]
    assert i["down_hit"] == 0 and i["up_hit"] == 100
    assert j["pending"] == 1 and j["n_up"] == 1 and j["up_hit"] == 100 and j["down_hit"] == 0
    assert k["unclear"] == 1 and k["down_hit"] == 100 and k["missing"] == 1
    assert "独立涨跌预测" in tpl.render(diagnostics=data)


def test_mock_visible_but_never_mixed_with_weekly_results(put):
    put(t5=3)
    put(day=1, version="mock", t5=-9)
    pool = stats.sample_set(include_mock=True)
    assert len(stats.strategy_stats(samples=pool)) == 2
    assert stats.last_observed_day(samples=pool) == DAYS[0]
    assert stats.weekly_compare(DAYS[1], samples=pool)["this"]["n"] == 1
    assert stats.weekly_errors(DAYS[1], samples=pool) == []


def test_repeated_analyses_do_not_create_an_alert(put):
    from stock_monitor import alerts

    for i in range(3):
        put(day=0, t5=3)
        put(day=5, t5=-3)
    assert not alerts.check_hit_rate_drop(DAYS[11])
    for day in (1, 2, 6, 7):
        put(day=day, t5=3 if day < 5 else -3)
    assert len(alerts.check_hit_rate_drop(DAYS[13])) == 1


def test_stale_proposals_never_write_templates(put, monkeypatch, tmp_path):
    monkeypatch.setattr(iterate.analyzer, "STRATEGY_DIR", tmp_path)
    with get_db() as db:
        for evidence in ({}, {"model": "a", "prompt_hash": "old"}):
            cur = db.execute(
                """INSERT INTO iteration_proposals(base_version, proposed_version, trigger_stats,
                         changes, content, status, created_at) VALUES ('v1','v2',?,'[]','old','pending',?)""",
                (json.dumps(evidence), DAYS[0]),
            )
            assert cur.lastrowid
    for n in (1, 2):
        assert not iterate.decide(n, True)["ok"]
        assert iterate.decide(n, False)["ok"]
    assert not (tmp_path / "v2.md").exists()


def test_paired_comparison_only_counts_same_symbol_same_day(put):
    put(version="v1", outlook={"5": "up"})
    put(version="v2", outlook={"5": "down"})
    put(version="v2", symbol="600001", outlook={"5": "up"})
    put(version="v1", day=1, outlook={"5": "up"})
    put(version="v2", day=1, outlook={"5": "unclear"})
    put(version="v1", day=2, outlook={"5": "up"})
    put(version="v2", day=2, outlook={"5": "down"}, model="old")
    pair = diagnostics.summary()["pairs"][0]
    assert (pair["compared"], pair["both_explicit"], pair["a_hits"], pair["b_hits"]) == (2, 1, 1, 0)
