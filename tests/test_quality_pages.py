from fastapi.testclient import TestClient

from stock_monitor import analyzer
from stock_monitor.db import get_db
from stock_monitor.main import app
from tests.ai_reply import plan_reply as reply
from tests.test_analyzer import fake_live_snapshot
from tests.test_decision_quality import run

client = TestClient(app)


def test_review_evidence_and_history(tmp_db, monkeypatch):
    snap = fake_live_snapshot(monkeypatch)
    result = analyzer._save_analysis(run(monkeypatch, snap, reply("buy")))
    detail = client.get("/analysis/" + str(result["id"])).text
    assert "offline" in detail and "收盘条件跟踪" in detail and "短期有修复机会" in detail
    assert "数值核对" in detail and "1305.17" in detail and "20%" in detail
    assert "多周期量化证据" in detail
    with get_db() as db:
        db.execute(
            """UPDATE analyses SET decision='avoid', suggested_position=1,
                   snapshot='{"stock":{"symbol":"600519"}}', entry_trigger=NULL WHERE id=?""",
            (result["id"],),
        )
    old = client.get("/analysis/" + str(result["id"])).text
    assert "仓位系数" not in old and "旧记录" in old
    review = client.get("/review").text
    assert "样本核验与风险" in review and "输入质量" in review and "所有来源" not in review
    assert "收盘条件跟踪" not in client.get("/review/conditions").text
    assert "当前模型" in client.get("/iterate").text


def test_local_evidence_is_lazy(tmp_db, monkeypatch):
    from stock_monitor import evidence

    def fail(*a, **k):
        raise AssertionError("首屏不能做全市场计算")

    monkeypatch.setattr(evidence, "build", fail)
    assert "/stock/600519/quant" in client.get("/stock/600519").text
    assert "/review/conditions" in client.get("/monitor").text
    assert "尚无" in client.get("/stock/600519/quant").text
