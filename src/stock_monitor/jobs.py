"""轻量后台任务：提交立即返回，线程执行，前端轮询状态。

分析/批量精选/日循环这类耗时操作（LLM 思考模型 30~90 秒）不再阻塞 HTTP 请求。
单进程内存实现，个人工具够用；服务重启任务丢失（可重新提交，无副作用）。
"""
import threading
import time
import uuid

_jobs: dict[str, dict] = {}
_lock = threading.Lock()


def submit(name: str, fn) -> str | None:
    """提交任务。同名任务运行中返回 None（防重复点击）。"""
    with _lock:
        for j in _jobs.values():
            if j["name"] == name and j["status"] in ("queued", "running"):
                return None
        job_id = uuid.uuid4().hex[:8]
        _jobs[job_id] = {
            "id": job_id, "name": name, "status": "queued",
            "created": time.time(), "result": None, "error": None,
        }
    threading.Thread(target=_run, args=(job_id, fn), daemon=True).start()
    return job_id


def _run(job_id: str, fn) -> None:
    with _lock:
        _jobs[job_id]["status"] = "running"
    try:
        result = fn()
        with _lock:
            _jobs[job_id].update(status="done", result=str(result), finished=time.time())
    except Exception as e:
        with _lock:
            _jobs[job_id].update(status="error", error=str(e), finished=time.time())


def get(job_id: str) -> dict | None:
    with _lock:
        return dict(_jobs.get(job_id)) if job_id in _jobs else None


def find_running(name: str) -> dict | None:
    with _lock:
        for j in _jobs.values():
            if j["name"] == name and j["status"] in ("queued", "running"):
                return dict(j)
    return None


def summary() -> dict:
    """给前端轮询的精简状态：运行中 + 最近完成（3 分钟内）。"""
    now = time.time()
    with _lock:
        jobs = sorted(_jobs.values(), key=lambda j: j["created"], reverse=True)
    running, recent_done = [], []
    for j in jobs:
        if j["status"] in ("queued", "running"):
            running.append({"name": j["name"], "status": j["status"], "created": j["created"]})
        elif j["status"] in ("done", "error") and now - j.get("finished", 0) < 180:
            recent_done.append({
                "name": j["name"], "status": j["status"],
                "result": j["result"], "error": j["error"], "finished": j["finished"],
            })
    return {"running": running[:5], "recent_done": recent_done[:5]}
