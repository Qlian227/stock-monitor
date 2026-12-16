import time
import threading
import pytest
import httpx
from stock_monitor import jobs, analysis_worker, llmtools


def test_analysis_timeout(monkeypatch):
    monkeypatch.setattr(jobs, "stage", lambda *args: None)
    with pytest.raises(TimeoutError):
        analysis_worker.run("002639", "v1", [], ".", limit=0)


def test_cancel_in_progress(tmp_db):
    started = threading.Event()
    def work():
        jobs.stage("报价", 90)
        started.set()
        for _ in range(200):
            jobs.check_cancel()
            time.sleep(.01)
    job = jobs.submit("analyze:002639", work, resources=("llm",))
    assert started.wait(2)
    assert jobs.get(job)["stage"] == "报价"
    assert jobs.cancel(job)
    for _ in range(100):
        if jobs.get(job)["status"] == "cancelled":
            break
        time.sleep(.01)
    assert jobs.get(job)["status"] == "cancelled"
    assert not jobs.cancel(job)
    assert not jobs.find_running("analyze:002639")


def test_filter_and_incomplete(monkeypatch):
    def get(url, params, timeout):
        assert '(SECURITY_CODE="002639")' in params["filter"]
        assert "2026-06-15" in params["filter"]
        assert timeout <= 5
        return httpx.Response(200, request=httpx.Request("GET", url),
                              json={"success": True, "result": {"count": 501, "data": []}})
    monkeypatch.setattr(httpx, "get", get)
    with pytest.raises(ValueError, match="不完整"):
        llmtools._holder_changes("002639", "2026-06-15")
