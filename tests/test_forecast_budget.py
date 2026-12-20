"""只使用本地临时账本与模拟传输。不能读取真实配置或发起收费请求。"""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from stock_monitor import analyzer, deep_research
from stock_monitor.forecast import budget, run

USAGE = dict(
    prompt_tokens=25,
    completion_tokens=17,
    total_tokens=42,
    prompt_cache_hit_tokens=4,
    prompt_cache_miss_tokens=21,
    completion_tokens_details=dict(reasoning_tokens=11),
)


def case(i):
    return dict(id=i, s=f"{i:06}", style="v1", n=5, d="2025-01-01")


def hold(book, i=1, **kw):
    cap = book.capped(dict(messages=["sensitive text"], **kw))
    return book.reserve(case(i), "ordinary", "submit_research", cap, deep_research.digest(cap))


@pytest.mark.parametrize(
    "values", [(0, 100, 20), (2, 5, 6), (2, 2**24, 400000), (True, 100, 100), (1, None, 300)]
)
def test_invalid_budget(values):
    with pytest.raises(budget.BudgetError):
        budget.Limits(*values)


def test_ledger_does_not_auto_create_or_reset(tmp_path):
    path = tmp_path / "budget.db"
    with pytest.raises(FileNotFoundError):
        budget.Budget(path)
    assert not path.exists()
    limits = budget.Limits(6, 5000, 256)
    book = budget.create(path, limits)
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        budget.create(path, limits)
    key = hold(book)
    reopened = budget.Budget(path)
    assert reopened.status()["held"] > 1280 and reopened.status()["pending"] == 1
    with pytest.raises(budget.BudgetError, match="重复"):
        hold(reopened)
    reopened.settle(key, USAGE)
    assert book.status() == dict(**book.manifest, calls=1, pending=0, confirmed=42, held=0, stopped=False)
    with pytest.raises(budget.BudgetError):
        book.settle(key, USAGE)
    with pytest.raises(budget.BudgetError, match="重复"):
        hold(book)
    assert b"sensitive text" not in path.read_bytes()
    with closing(sqlite3.connect(path)) as con:
        assert con.execute("SELECT hit,miss,reasoning FROM calls").fetchone() == (4, 21, 11)
    other = hold(book, 2)
    reopened.stop()
    with pytest.raises(budget.BudgetError, match="停止"):
        hold(book, 3)
    book.settle(other, USAGE)
    assert reopened.status()["confirmed"] == 84


def test_limits_are_atomic_across_connections(tmp_path):
    book = budget.create(tmp_path / "budget.db", budget.Limits(5, 300000, 32))

    def worker(i):
        try:
            return hold(budget.Budget(book.path), i)
        except budget.BudgetError:
            return None

    with ThreadPoolExecutor(10) as pool:
        results = list(pool.map(worker, range(40)))
    assert len({k for k in results if k}) == 5
    assert book.status()["calls"] == 5
    with pytest.raises(budget.BudgetError, match="请求数"):
        book.preflight(1)


def test_input_held_and_output_limit(tmp_path):
    book = budget.create(tmp_path / "local", budget.Limits(50, 2000, 120))
    assert book.capped({}) == dict(max_tokens=120)
    assert book.capped({"max_tokens": 9000}) == dict(max_tokens=120)
    assert book.capped({"max_tokens": 5}) == dict(max_tokens=5)
    with pytest.raises(budget.BudgetError, match="上限|限制"):
        book.reserve(case(1), "a", "b", {}, deep_research.digest({}))
    with pytest.raises(budget.BudgetError, match="摘要"):
        book.reserve(case(1), "a", "b", book.capped({}), "untrusted")
    with pytest.raises(budget.BudgetError, match="总 token"):
        hold(book, secret="资料" * 500)
    ticket = hold(book)
    with pytest.raises(budget.BudgetError, match="总 token"):
        hold(book, 2)
    book.settle(ticket, USAGE)
    second = hold(book, 2, max_tokens=16)
    with pytest.raises(budget.BudgetError, match="超出"):
        book.settle(second, USAGE)
    assert book.status()["confirmed"] == 84 and book.status()["stopped"]


@pytest.mark.parametrize(
    "receipt",
    [
        None,
        {},
        dict(USAGE, total_tokens=43),
        dict(USAGE, prompt_cache_hit_tokens=25),
        dict(USAGE, completion_tokens_details={"reasoning_tokens": 28}),
    ],
)
def test_invalid_receipt_retains_reservation(tmp_path, receipt):
    book = budget.create(tmp_path / "book", budget.Limits(3, 120000, 1024))
    ticket = hold(book)
    with pytest.raises(budget.BudgetError):
        book.settle(ticket, receipt)
    assert book.status()["pending"] == 1 and book.status()["stopped"]
    with pytest.raises(budget.BudgetError):
        hold(book, 2)


def design(tmp_path):
    (tmp_path / "inputs").mkdir()
    rows = []
    for i in range(1, 3):
        h = run.save(tmp_path / "inputs" / f"{i:03}.json", {"s": case(i)["s"]})
        rows.append(dict(**case(i), input=h))
    return run.save(tmp_path / "design.json", dict(rows=rows, model="deepseek-flash", mode="strict_tool"))


def test_no_budget_no_settings_or_requests(tmp_path, monkeypatch):
    h = design(tmp_path)
    monkeypatch.setattr(run, "load_settings", lambda *a: pytest.fail("不允许打开设置"))
    monkeypatch.setattr(analyzer, "_post_chat", lambda *a: pytest.fail("不允许联网"))
    with pytest.raises(SystemExit):
        run.main([str(tmp_path), h, "ordinary", "--settings-from", "not-real.db"])
    with pytest.raises(budget.BudgetError):
        run.run(tmp_path, h, "ordinary", 1, settings_from=tmp_path / "not-real.db")
    book = budget.create(tmp_path / "book", budget.Limits(1, 50000, 1000))
    with pytest.raises(budget.BudgetError, match="请求数"):
        run.run(tmp_path, h, "ordinary", 1, budget=book, settings_from=tmp_path / "not-real.db")
    assert not (tmp_path / "ordinary").exists()
    (tmp_path / "stopped.json").touch()
    with pytest.raises(ValueError, match="终止"):
        run.run(tmp_path, h, "ordinary", 1, budget=book)


@pytest.mark.parametrize("outcome", ["success", "cut", "network", "limit"])
def test_cost_gate_at_transport(tmp_path, monkeypatch, outcome):
    h = design(tmp_path)
    book = budget.create(tmp_path / "book", budget.Limits(2, 5000 if outcome != "limit" else 150, 128))
    calls = []
    mock_config = dict(
        model="deepseek-flash", base_url="https://api.deepseek.com", api_key="unit-test-only-key"
    )
    monkeypatch.setattr(analyzer, "llm_config", lambda: mock_config.copy())

    def simulated(conf, payload):
        assert book.status()["pending"] == 1
        assert payload["max_tokens"] == 128
        calls.append(deep_research.digest(payload))
        if outcome == "network":
            raise analyzer.LLMServiceError("连接失败")
        return dict(
            usage=USAGE, choices=[dict(message={}, finish_reason="length" if outcome == "cut" else "stop")]
        )

    monkeypatch.setattr(analyzer, "_post_chat", simulated)

    def fake_perform(folder, row, branch, result, *args, **kw):
        analyzer._post_chat(
            dict(mock_config, single_attempt=True), dict(tools=[dict(function=dict(name="submit_research"))])
        )
        raise run.Rejected("insufficient")

    monkeypatch.setattr(run, "perform", fake_perform)
    before = os.environ.get("LLM_API_KEY")
    monkeypatch.setattr(run, "load_settings", lambda path: os.environ.update(LLM_API_KEY="test-marker"))

    def execute():
        run.run(tmp_path, h, "ordinary", 1, budget=book, settings_from=tmp_path / "mock")

    if outcome == "success":
        execute()
    else:
        with pytest.raises(RuntimeError, match="已停止"):
            execute()
    assert analyzer._post_chat is simulated and os.environ.get("LLM_API_KEY") == before
    state = book.status()
    assert state["calls"] == len(calls) == {"success": 2, "cut": 1, "network": 1, "limit": 0}[outcome]
    assert state["confirmed"] == {"success": 84, "cut": 42, "network": 0, "limit": 0}[outcome]
    assert state["pending"] == int(outcome == "network")
    assert state["stopped"] == (outcome != "success")
    if calls:
        result = json.loads((tmp_path / "ordinary/results/001.json").read_bytes())
        assert not result["ok"] and result["requests"] == [calls[0]]
    assert b"unit-test-only-key" not in book.path.read_bytes()
