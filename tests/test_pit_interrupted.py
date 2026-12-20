import json

import pytest

from stock_monitor.forecast import run
from stock_monitor.pit import interrupted, protocol, publish, score
from stock_monitor.pit.library import IntegrityError


def test_stopped_run_never_enters_normal_grading(tmp_path):
    h = run.save(tmp_path / "stopped.json", {})
    with pytest.raises(ValueError, match="已终止"):
        protocol.verify(tmp_path, h, h)
    with pytest.raises(ValueError, match="已终止"):
        protocol.seal(tmp_path, h, h)
    with pytest.raises(ValueError, match="终止"):
        run.run(tmp_path, h, "ordinary", 1)
    with pytest.raises(ValueError, match="不能"):
        publish.export(tmp_path, tmp_path, "trial", h)
    assert not (tmp_path / "submissions.json").exists()


def test_preview_does_not_load_settings_or_call_transport(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "load_settings", lambda *a: pytest.fail("不能读取设置"))
    monkeypatch.setattr(run, "run", lambda *a: pytest.fail("不能执行评测"))
    h = run.save(tmp_path / "design.json", {"rows": [{}, {}]})
    run.main([str(tmp_path), h, "disprove", "--preview", "--settings-from", "never.db"])
    assert "6 次" in capsys.readouterr().out
    run.main([str(tmp_path), h, "ordinary", "--preview"])
    assert "2 次" in capsys.readouterr().out


def test_interruption_keeps_consumption_and_blocks_gaps(tmp_path):
    root = tmp_path / "disprove"
    folder = root / "started"
    folder.mkdir(parents=True)
    case = {"id": 1, "s": "002472"}
    version = "a" * 64

    def inspect(path):
        return interrupted._pending(path, case, "001.json", "disprove", version)

    initial = dict(
        **case,
        stage="disprove",
        version=version,
        view="blocked",
        ok=False,
        calls=[],
        tokens=0,
        receipts=0,
        requests=[],
    )
    assert inspect(None)["view"] == "not_started"
    run.save(folder / "001.json", initial)
    assert inspect(root)["view"] == "unfinished"
    req = "b" * 64
    run.save(folder / "1-challenge_sources.stage", dict(request=req))
    assert inspect(root)["ok"] is None and inspect(root)["receipts"] == 0
    run.save(folder / "1-path_analysis.stage", dict(request="d" * 64))
    with pytest.raises(IntegrityError, match="跳过"):
        inspect(root)
    run.save(
        folder / "1-challenge_sources.receipt",
        dict(request=req, response="c" * 64, prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    item = inspect(root)
    assert item["tokens"] == 15 and item["receipts"] == 1 and len(item["calls"]) == 2
    assert publish.why(item) == "中途中止"
    (folder / "1-path_analysis.stage").write_text(json.dumps(dict(request=req)))
    with pytest.raises(IntegrityError, match="重复"):
        inspect(root)


def test_report_denominators_for_started_and_unstarted():
    rows = []
    for i, k in enumerate(["not_started", "unfinished", "blocked", "unclear", "down", "up"]):
        views = dict.fromkeys(score.VERSIONS, "down")
        views["disprove"] = k
        outcomes = {
            v: dict(
                receipts=0,
                calls=[],
                tokens=0,
                stage=v,
                side=None,
                seconds=None,
                ok=(k not in ("blocked", "unfinished", "not_started")),
                reason=None,
            )
            for v in protocol.BRANCHES
        }
        rows.append(
            dict(
                s=str(i),
                d="2025-01-02",
                end="2025-01-09",
                style="v1",
                n=5,
                year="2025",
                timing="仅日期",
                regime="普跌",
                information="缺财报",
                views=views,
                gain=-1,
                status="confirmed",
                probabilities={},
                outcomes=outcomes,
            )
        )
    report = interrupted.summarize(rows)
    info = report["overall"]["disprove"]
    assert (info["planned"], info["attempts"], info["unfinished"], info["not_started"]) == (6, 4, 1, 1)
    assert (info["available"], info["blocked"], info["unclear"], info["correct"], info["wrong"]) == (
        3,
        1,
        1,
        1,
        1,
    )
    assert report["paired"]["independent_disprove"]["overlap"] == 4
    assert report["checks"]["disprove"] and report["checks"]["incremental"]


def test_report_does_not_convert_forward_into_success_or_count_reused_stock_twice(tmp_path):
    row = dict(
        code="002472",
        gain=None,
        status="pending",
        name="</script><b>",
        date="2026-12-17",
        regime="普涨",
        style="短线动量",
        n=5,
        close=10,
        goal=None,
        alt=None,
        market=None,
        all={},
        cards=[],
        ref="a" * 64,
    )
    forward = dict(version=publish.SCHEMA, group="forward", rows=[row], label="前向")
    with pytest.raises(ValueError, match="合计"):
        publish.collect([forward, dict(forward, group="trial")])
    with pytest.raises(ValueError, match="到期"):
        publish.collect([dict(forward, rows=[dict(row, gain=42)])])
    page = tmp_path / "report.html"
    publish.write([forward], page, tmp_path / "report.csv")
    assert "</script><b>" not in page.read_text()
    assert publish._csv_safe("  +SUM(A1)").startswith("'")
    assert publish._text(tmp_path, {"ok": False}, "disprove", "001.json") is None
