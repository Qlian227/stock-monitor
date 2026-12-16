"""只用合成历史面板，阻断所有外部请求。"""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from stock_monitor import evidence
from stock_monitor.datasource import history


def panel(n=301, days=121):
    dates = tuple(pd.bdate_range(end="2026-11-30", periods=days).strftime("%Y-%m-%d"))
    return SimpleNamespace(
        dates=dates,
        symbols=tuple(f"{600000 + i}" for i in range(n)),
        close=np.full((n, days), 10.0),
        previous=np.full((n, days), 10.0),
        volume=np.full((n, days), 100.0),
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *a: pytest.fail("联网"))
    monkeypatch.setattr(evidence.cache, "peek", lambda key: None)


def evaluate(monkeypatch, p, *, day=None, market=None):
    monkeypatch.setattr(history, "panel", lambda asof: p)
    result = evidence.build("600000", day or p.dates[-1], market)
    json.dumps(result, allow_nan=False)
    return result


def test_ties_de_duplication_and_sufficient_distribution(monkeypatch):
    p = panel()
    q = evaluate(monkeypatch, p)
    assert q["bars"] == 121 and len(q["components"]) == 4 and 0 <= q["score"] <= 100
    assert all(r["change"] == 0 and r["percentile"] == 50 for r in q["periods"])
    s = q["similar"]
    assert s["matches"] == 300 and s["dates"] == 60
    for m in s["metrics"]:
        assert m["reliable"] and m["dates"] == 60 and m["n"] == 300
        assert m["mean"] == m["win_rate"] == m["p10"] == m["excess"] == 0
    assert all(ex["symbol"] != "600000" for ex in s["examples"])
    assert evidence.describe(q)


def test_only_past_bars_and_aligned_industry(monkeypatch):
    p = panel()
    day = p.dates[80]
    p.close[:, 81:] = 450
    p.volume[:, 81:] = 1e6
    rows = [{"f12": sym, "f100": "行业", "f2": 10} for sym in p.symbols[:5]]
    q = evaluate(monkeypatch, p, day=day, market={"date": day, "rows": rows})
    assert q["industry"] == "行业" and q["periods"][0]["industry_n"] == 4
    assert all(r["change"] in (0, None) for r in q["periods"])
    assert all(m["mean"] in (0, None) for m in q["similar"]["metrics"])
    assert all(ex["day"] < day for ex in q["similar"]["examples"])
    stale = evaluate(monkeypatch, p, day=day, market={"date": p.dates[-1], "rows": rows})
    assert stale["industry"] is None


def test_adjustment_gap_recent_listing_and_price_conflicts(monkeypatch):
    p = panel()
    p.close[0, -10:] = p.previous[0, -10:] = 5
    p.close[0, -26] = np.nan
    q = evaluate(monkeypatch, p)
    assert q["bars"] == 25 and q["score"] is None
    assert {r["days"]: r["change"] for r in q["periods"]}[20] == 0
    assert q["risk"]["drawdown20"] == 0
    bad = {"date": p.dates[-1], "rows": [{"f12": "600000", "f2": 8, "f100": "虚假"}]}
    assert not evaluate(monkeypatch, p, market=bad)["available"]
    p2 = panel()
    p2.close[0, -1] = np.nan
    assert not evaluate(monkeypatch, p2)["available"]


def test_one_day_or_few_events_suppress_distribution(monkeypatch):
    for p in [panel(301, 22), panel(8), panel(301, 1)]:
        q = evaluate(monkeypatch, p)
        assert all(
            not m["reliable"] and m["win_rate"] is None and m["p10"] is None for m in q["similar"]["metrics"]
        )
        assert q["warnings"] and not any("胜率" in line for line in evidence.describe(q))


def test_future_gaps_do_not_remove_selected_cases(monkeypatch):
    p = panel(51, 60)
    p.close[1, 21] = np.nan
    q = evaluate(monkeypatch, p)
    assert q["similar"]["matches"] == 50
    for m in q["similar"]["metrics"]:
        assert m["missing"] == 1 and m["n"] == 49 and m["dates"] == 10


def test_template_and_missing_data(monkeypatch):
    root = Path(__file__).parents[1] / "src/stock_monitor/web/templates"
    template = Environment(
        loader=FileSystemLoader(root), undefined=StrictUndefined, autoescape=True
    ).get_template("_quant.html")
    for p in [panel(), panel(2, 1)]:
        q = evaluate(monkeypatch, p)
        assert q["asof"] in template.render(quant=q)
    monkeypatch.setattr(
        history, "panel", lambda asof: (_ for _ in ()).throw(history.HistoryUnavailable("缺失"))
    )
    unavailable = evidence.build("600000", "2026-11-30")
    assert not unavailable["available"] and unavailable["score"] is None
    assert template.render(quant=unavailable)


def test_similar_outcomes_do_not_publish_when_half_of_cases_are_missing(monkeypatch):
    p = panel(101, 60)
    for j in range(1, 51):
        day = 21 + (j - 1) // 5
        p.close[j, day] = np.nan
    q = evaluate(monkeypatch, p)
    assert all(m["n"] == 50 and m["missing"] == 50 and not m["reliable"] for m in q["similar"]["metrics"])


def test_industry_excludes_peer_with_wrong_closing_quote(monkeypatch):
    p = panel()
    rows = [{"f12": s, "f100": "白酒", "f2": 10} for s in p.symbols[:4]]
    rows[1]["f2"] = 999
    q = evaluate(monkeypatch, p, market={"date": p.dates[-1], "rows": rows})
    assert q["periods"][0]["industry_n"] == 2 and q["periods"][0]["industry"] is None
