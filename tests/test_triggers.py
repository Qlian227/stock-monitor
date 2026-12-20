"""规则复盘只读收盘日期，未触发不计收益。"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from stock_monitor.db import get_db
from stock_monitor.datasource import history
from stock_monitor.review import triggers

DAYS = tuple(pd.bdate_range("2026-02-02", periods=36).strftime("%Y-%m-%d"))


@pytest.fixture
def prices(tmp_db, monkeypatch):
    p = SimpleNamespace(
        dates=DAYS,
        symbols=("600001",),
        close=np.full((1, 36), 10.0),
        previous=np.full((1, 36), 10.0),
        volume=np.full((1, 36), 100.0),
    )
    monkeypatch.setattr(history, "closed_days", lambda: list(DAYS))
    monkeypatch.setattr(history, "panel", lambda: p)
    return p


def save(
    *,
    price=11,
    invalid=8,
    ratio=None,
    asof=DAYS[5],
    day=DAYS[5],
    valid=3,
    source="live",
    quality="verified",
    version="v1",
    decision="buy",
):
    audit = {
        "quality": quality,
        "asof": asof,
        "entry": {"kind": "close_above", "price": price, "volume_ratio_min": ratio, "valid_days": valid},
        "invalid_if": {"kind": "close_below", "price": invalid},
    }
    with get_db() as db:
        return db.execute(
            """INSERT INTO analyses(symbol,decision,strategy_version,snapshot,source,created_at)
                          VALUES('600001',?,?,?,?,?)""",
            (decision, version, json.dumps({"audit": audit}), source, day + " 11:00:00"),
        ).lastrowid


def test_de_dup_detail_priority_and_sources(prices):
    first = save(price=10, invalid=10)
    other = save(price=10)
    save(source="backfill", price=10)
    save(version="mock")
    save(version="v2", quality="partial")
    save(decision="hold", version="v2")
    report = triggers.summary()
    assert report["total"] == 1 and report["rows"][0]["id"] == first
    assert report["counts"]["invalid"] == 1 and report["deduped"] == 1
    assert triggers.summary(analysis_id=other)["counts"]["triggered"] == 1
    assert triggers.summary(source="backfill")["total"] == 1
    assert triggers.summary(source="")["total"] == 2
    jinja = Environment(
        loader=FileSystemLoader(Path(__file__).parents[1] / "src/stock_monitor/web/templates"),
        undefined=StrictUndefined,
        autoescape=True,
    )
    from stock_monitor import styles
    jinja.globals.update(styles=styles)
    assert f"/analysis/{first}" in jinja.get_template("_triggers.html").render(triggers=report)


def test_wait_later_anchor_volume_threshold_and_split_return(prices):
    prices.volume[0, 8] = 150
    prices.close[0, 9:] = 5.5
    prices.previous[0, 9] = 5
    prices.previous[0, 10:] = 5.5
    save(day=DAYS[7], price=10, ratio=1.5)
    save(asof=DAYS[7], price=10, ratio=1.5, version="v2")
    for row in triggers.summary()["rows"]:
        assert row["status"] == "triggered" and row["event_day"] == DAYS[8]
        assert row["returns"] == {"1": 10.0, "5": 10.0, "20": 10.0}


def test_expired_pending_and_not_counted_as_loss(prices):
    save(day=DAYS[-1])
    save(valid=1)
    save(version="invalid", valid=0)
    report = triggers.summary()
    assert report["counts"]["pending"] == 2 and report["counts"]["expired"] == 1
    assert all(v is None for row in report["rows"] for v in row["returns"].values())


@pytest.mark.parametrize("field,value", [("previous", 5), ("close", np.nan), ("volume", 0)])
def test_no_false_trigger_after_missing_or_corporate_action(prices, field, value):
    save(price=10)
    getattr(prices, field)[0, 6] = value
    assert triggers.summary()["counts"]["pending"] == 1


def test_missing_price_after_trigger_keeps_only_finished_terms(prices):
    save(price=10)
    prices.close[0, 8] = np.nan
    row = triggers.summary()["rows"][0]
    assert row["returns"] == {"1": 0.0, "5": None, "20": None}


def test_missing_calendar_day_and_insufficient_prior_volume(prices, monkeypatch):
    save(price=10, day=DAYS[0], asof=DAYS[0], ratio=1)
    save(price=10)
    prices.dates = DAYS[:6] + DAYS[7:]
    assert triggers.summary()["counts"]["pending"] == 2
    monkeypatch.setattr(history, "closed_days", lambda: [])
    assert triggers.summary()["counts"]["pending"] == 2


def test_calendar_skips_a_real_session_and_cannot_move_trigger(prices, monkeypatch):
    save(price=10)
    monkeypatch.setattr(history, "closed_days", lambda: DAYS[:6] + DAYS[7:])
    assert triggers.summary()["counts"]["pending"] == 1


def test_parse_error_is_ignored_and_price_only_fails_volume(prices):
    record = save(price=10)
    with get_db() as db:
        db.execute("UPDATE analyses SET snapshot='{' WHERE id=?", (record,))
    save(price=10, ratio=1.25)
    assert triggers.summary()["counts"]["expired"] == 1


def test_asof_split_before_later_decision_and_single_day_wait(prices):
    prices.previous[0, 6] = 5
    save(day=DAYS[7], price=10)
    assert triggers.summary()["counts"]["pending"] == 1
