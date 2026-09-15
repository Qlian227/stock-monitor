"""自我迭代机制测试：门槛保护、提案生成、人工审核（不自动切默认版本）。"""
import json

import pytest

from stock_monitor import iterate
from stock_monitor.db import get_db


def seed_buy(db, symbol, t5, conf=0.6, created="2026-08-01", version="v1", board_pct=1.0):
    cur = db.execute(
        """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                 price_at_decision, strategy_version, snapshot, created_at)
           VALUES (?, ?, 'buy', ?, '[]', '[]', '', 10.0, ?, ?, ?)""",
        (symbol, symbol, conf, version,
         json.dumps({"stock": {"board_today": {"pct_change": board_pct}}}), created),
    )
    db.execute(
        """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close, t5_pct, excess_t5_pct)
           VALUES (?, ?, 'buy', 10.0, ?, ?)""",
        (cur.lastrowid, symbol, t5, t5 - 1),
    )


@pytest.fixture
def no_index(monkeypatch):
    """归因切片依赖沪深300行情，注入固定涨跌。"""
    import pandas as pd

    dates = [f"2026-08-{d:02d}" for d in range(1, 21)]
    closes = [3000 + (i if i % 2 == 0 else -5) for i in range(20)]
    df = pd.DataFrame({"date": dates, "close": closes})
    import stock_monitor.report as report_mod
    monkeypatch.setattr(report_mod, "_csi300_daily", lambda: df)
    return dates


class TestThreshold:
    def test_below_threshold_rejected(self, tmp_db, no_index):
        with get_db() as db:
            for i in range(10):
                seed_buy(db, f"6{i:05d}", 1.0, created=f"2026-08-0{i % 9 + 1:02d}")
        result = iterate.generate_proposal("v1")
        assert result["ok"] is False
        assert "门槛未达标" in result["reason"]

    def test_meets_threshold_by_count(self, tmp_db, no_index):
        with get_db() as db:
            for i in range(55):
                seed_buy(db, f"6{i:05d}", 1.0 if i % 2 == 0 else -1.0, conf=0.8 if i % 2 else 0.5,
                         created=f"2026-08-{i % 19 + 1:02d}")
        th = iterate.threshold_status("v1")
        assert th["n_tracked_buys"] == 55 and th["ok"]


class TestProposal:
    def test_proposal_generated_with_evidence(self, tmp_db, no_index):
        with get_db() as db:
            for i in range(60):
                # 大盘跌日买入普遍亏损（构造系统性偏差）
                day = f"2026-08-{i % 19 + 1:02d}"
                idx_down = (int(day[-2:]) % 2 == 1)
                seed_buy(db, f"6{i:05d}", -3.0 if idx_down else 2.0, conf=0.8, created=day, board_pct=-1.0 if idx_down else 1.0)
        result = iterate.generate_proposal("v1")
        assert result["ok"], result
        assert result["n_changes"] >= 1
        assert any("大盘收跌日买入命中率" in c["evidence"] for c in result["changes"])
        proposals = iterate.list_proposals()
        assert len(proposals) == 1 and proposals[0]["status"] == "pending"

    def test_no_bias_no_proposal(self, tmp_db, no_index):
        with get_db() as db:
            for i in range(60):
                seed_buy(db, f"6{i:05d}", 2.0, conf=0.6, created=f"2026-08-{i % 19 + 1:02d}")
        result = iterate.generate_proposal("v1")
        assert result["ok"] is False  # 无显著偏差不产出


class TestDecide:
    def test_approve_writes_file_not_default(self, tmp_db, tmp_path, no_index, monkeypatch):
        from stock_monitor import analyzer

        strategy_dir = tmp_path / "strategy"
        strategy_dir.mkdir()
        (strategy_dir / "v1.md").write_text("base\n\n## 输出格式\njson", encoding="utf-8")
        monkeypatch.setattr(analyzer, "STRATEGY_DIR", strategy_dir)

        with get_db() as db:
            for i in range(60):
                day = f"2026-08-{i % 19 + 1:02d}"
                idx_down = (int(day[-2:]) % 2 == 1)
                seed_buy(db, f"6{i:05d}", -3.0 if idx_down else 2.0, conf=0.8, created=day)
        result = iterate.generate_proposal("v1")
        assert result["ok"]
        proposed = result["proposed_version"]

        out = iterate.decide(result["id"], approve=True)
        assert out["ok"] is True and "通过" in out["msg"]
        assert (strategy_dir / f"{proposed}.md").exists()
        assert "迭代修订" in (strategy_dir / f"{proposed}.md").read_text(encoding="utf-8")
        # v1 原文不动，默认版本概念上未切换
        assert (strategy_dir / "v1.md").read_text(encoding="utf-8") == "base\n\n## 输出格式\njson"
        assert iterate.list_proposals()[0]["status"] == "approved"

    def test_reject_keeps_no_file(self, tmp_db, tmp_path, no_index, monkeypatch):
        from stock_monitor import analyzer

        strategy_dir = tmp_path / "strategy"
        strategy_dir.mkdir()
        (strategy_dir / "v1.md").write_text("base\n\n## 输出格式\njson", encoding="utf-8")
        monkeypatch.setattr(analyzer, "STRATEGY_DIR", strategy_dir)
        with get_db() as db:
            for i in range(60):
                day = f"2026-08-{i % 19 + 1:02d}"
                idx_down = (int(day[-2:]) % 2 == 1)
                seed_buy(db, f"6{i:05d}", -3.0 if idx_down else 2.0, conf=0.8, created=day)
        result = iterate.generate_proposal("v1")
        iterate.decide(result["id"], approve=False)
        assert not (strategy_dir / f"{result['proposed_version']}.md").exists()
        assert iterate.list_proposals()[0]["status"] == "rejected"

    def test_double_decide_rejected(self, tmp_db, tmp_path, no_index, monkeypatch):
        from stock_monitor import analyzer

        strategy_dir = tmp_path / "strategy"
        strategy_dir.mkdir()
        (strategy_dir / "v1.md").write_text("b\n\n## 输出格式\nj", encoding="utf-8")
        monkeypatch.setattr(analyzer, "STRATEGY_DIR", strategy_dir)
        with get_db() as db:
            for i in range(60):
                day = f"2026-08-{i % 19 + 1:02d}"
                idx_down = (int(day[-2:]) % 2 == 1)
                seed_buy(db, f"6{i:05d}", -3.0 if idx_down else 2.0, conf=0.8, created=day)
        result = iterate.generate_proposal("v1")
        iterate.decide(result["id"], True)
        out = iterate.decide(result["id"], True)
        assert out["ok"] is False and "已处理过" in out["msg"]
