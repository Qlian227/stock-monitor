"""复盘报告生成器测试：合成决策验证统计与验收判定。"""

import json

import pytest

from stock_monitor import report
from stock_monitor.db import get_db

from .review_samples import local_review
from .review_samples import snapshot as audited


@pytest.fixture(autouse=True)
def _calendar(monkeypatch):
    local_review(monkeypatch)


def seed_outcome(db, symbol, decision, t5, excess=None, conf=0.6, version="v1",
                 created="2026-08-03", snapshot=None):
    cur = db.execute(
        """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                 price_at_decision, strategy_version, snapshot, created_at)
           VALUES (?, ?, ?, ?, '[]', '[]', '', 10.0, ?, ?, ?)""",
        (symbol, symbol, decision, conf, version,
         audited(created, version, json.loads(snapshot or "{}").get("stock")), created+" 16:00:00"),
    )
    db.execute(
        """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close, t5_pct, excess_t5_pct)
           VALUES (?, ?, ?, 10.0, ?, ?)""",
        (cur.lastrowid, symbol, decision, t5, excess if excess is not None else t5),
    )


class TestAcceptance:
    def test_all_pass_when_metrics_good(self):
        values = [70.0, 1.2, 3.0, 8.0]
        assert all(judge(v) for (_, _, judge), v in zip(report.ACCEPTANCE, values))

    def test_boundary_values(self):
        values = [55.0, 0.5, 0.0, 15.0]  # 恰好达标
        assert all(judge(v) for (_, _, judge), v in zip(report.ACCEPTANCE, values))

    def test_none_values_fail_closed(self):
        assert all(not judge(None) for _, _, judge in report.ACCEPTANCE)


class TestAttribution:
    def test_slices_with_synthetic_buys(self, tmp_db, monkeypatch):
        import pandas as pd

        dates = [f"2026-08-0{d}" for d in (3, 4)]
        csi = pd.DataFrame({"date": ["2026-07-31"] + dates, "close": [3000, 3060, 3030]})
        monkeypatch.setattr(report, "_csi300_daily", lambda: csi)

        with get_db() as db:
            # 8-03 大盘涨日、板块涨、高置信 → 盈利；8-04 大盘跌日、板块跌、低置信 → 亏损
            seed_outcome(db, "600001", "buy", 3.0, excess=2.5, conf=0.8, created="2026-08-03",
                         snapshot='{"stock": {"board_today": {"pct_change": 1.5}}}')
            seed_outcome(db, "600002", "buy", -2.0, excess=-1.5, conf=0.5, created="2026-08-04",
                         snapshot='{"stock": {"board_today": {"pct_change": -1.0}}}')

        slices = report.attribution_slices()
        by_name = {s["name"]: s for s in slices}
        up_day = by_name["大盘环境"]
        assert up_day["a"]["n"] == 1 and up_day["a"]["hit_rate"] == 100.0
        assert up_day["b"]["n"] == 1 and up_day["b"]["hit_rate"] == 0.0
        conf = by_name["置信度校准"]
        assert conf["a"]["n"] == 1 and conf["b"]["n"] == 1
        board = by_name["板块顺逆势"]
        assert board["a"]["n"] == 1 and board["b"]["n"] == 1  # 逆势=板块跌日买


def test_attribution_ignores_mock_flat_and_missing_confidence(tmp_db):
    with get_db() as db:
        seed_outcome(db,"000001","buy",4,created="2026-08-03",snapshot='{"stock":{"board_today":{"pct_change":0}}}')
        seed_outcome(db,"000002","buy",-12,version="mock")
        seed_outcome(db,"000003","buy",4,conf=0.8,snapshot='{"stock":{"board_today":{"pct_change":0}}}')
        db.execute("UPDATE analyses SET confidence=NULL WHERE symbol='000001'")
    data={s['name']:s for s in report.attribution_slices(index_pct={"2026-08-03":0})}
    for name in ("大盘环境","板块顺逆势"):
        s=data[name]
        assert s['na']==1 and s['a']['n']==s['b']['n']==0
    assert sum(g["n"] for g in data["置信度-收益单调性"]["buckets"])==1
    assert data["置信度校准"]["a"]["n"]==1


def test_constant_position_does_not_emit_nan(tmp_db):
    with get_db() as db:
        for i in range(10):
            seed_outcome(db,f"{i:06}","buy",i%4)
        db.execute("UPDATE analyses SET suggested_position=0.2")
    items=report.attribution_slices(index_pct={})
    assert next(s for s in items if s["name"]=="建议仓位相关性")["corr"] is None
