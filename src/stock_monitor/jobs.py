"""轻量后台任务：提交立即返回，线程执行，前端轮询状态。

分析/批量精选/日循环这类耗时操作（LLM 思考模型 30~90 秒）不再阻塞 HTTP 请求。
单进程内存实现，个人工具够用；服务重启任务丢失（可重新提交，无副作用）。

- 资源池与排队（DECISION-13）：任务可声明资源键（"llm" / "quote"），两池信号量限制
  全局并发（池大小入 config，env 可覆盖）；资源不足时任务在自身线程内排队而非被拒绝，
  队列位次经 summary() 暴露给前端展示（「排队中，前面还有 N 个任务」）。
- 结构化进度（DECISION-12）：任务内部经 report() 上报 {total, done, failed,
  current_label, failures}，summary() 带出；任务结束（done/error）且有进度时落库
  job_runs 表，页面晚开可补看（只记结果，不用于恢复）。
- 同股互斥登记（DECISION-13 兜底）：批量任务内逐只分析与单股 analyze:{sym} 共享
  try_acquire_symbol 登记表，防同股双跑（机制说明：不用任务名前缀而用独立登记表，
  因为批量是单任务，逐只占用/释放才能精确到「正在分析的那只」而非整批）。
"""
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime

from .config import get_settings
from .db import dumps, get_db, loads

log = logging.getLogger(__name__)

MAX_FAILURES = 20  # 失败清单落库/下发上限（L2C-7）：防大批量全失败时 JSON 与 toast 失控

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_local = threading.local()  # 任务线程 → job_id，供 report() 定位当前任务

# 资源池（DECISION-13）：首次使用时按 config 创建信号量并记录容量（算队列位次用）
_pools: dict[str, threading.BoundedSemaphore] = {}
_pool_sizes: dict[str, int] = {}
_POOL_SETTING = {"llm": "llm_pool_size", "quote": "quote_pool_size"}

# 同股互斥登记表：symbol → 占用者描述（批量分析 / analyze:{sym}）
_sym_locks: dict[str, str] = {}


def _pool(name: str) -> threading.BoundedSemaphore:
    """取资源池信号量，首次按 config 池大小创建（池大小 min=1）。"""
    with _lock:
        sem = _pools.get(name)
        if sem is None:
            size = max(1, int(getattr(get_settings(), _POOL_SETTING.get(name, ""), 1) or 1))
            sem = threading.BoundedSemaphore(size)
            _pools[name] = sem
            _pool_sizes[name] = size
        return sem


def submit(name: str, fn, resources: tuple = (), exclusive: bool = True) -> str | None:
    """提交任务。同名任务运行中返回 None（防重复点击；定时/手动同稳定名互斥仍靠它）。

    resources: 声明占用的资源池，如 ("llm",)、("quote",)、("llm", "quote")——运行前
    按池名排序逐池获取信号量（固定顺序防死锁），不足则任务线程排队等待，不拒绝
    （DECISION-13：排队而非拒绝）。exclusive=False 允许同名任务排队共存（批量分析
    重复提交走资源池排队，而不是被同名互斥挡回）。
    """
    with _lock:
        if exclusive:
            for j in _jobs.values():
                if j["name"] == name and j["status"] in ("queued", "running"):
                    return None
        job_id = uuid.uuid4().hex[:8]
        _jobs[job_id] = {
            "id": job_id, "name": name, "status": "queued",
            "created": time.time(), "result": None, "error": None,
            "resources": tuple(resources), "progress": None,
            "started": None, "finished": None,
        }
    threading.Thread(target=_run, args=(job_id, fn, tuple(resources)), daemon=True).start()
    return job_id


@contextmanager
def resource_slot(name: str):
    """直调任务细粒度占用资源池的轻量包装（DECISION-13/CB-3，L2C-6）。

    用于不经 jobs.submit 的 interval/cron 直调任务（做T计划生成/事件确认的 LLM 调用段）：
    在 LLM 调用段包装而非整任务入池——watch_cycle 一轮大部分时间是盯价、tplan 逐股拉 K
    都不是 LLM，整任务占池会超占并饿死分析类任务。池满时阻塞等待（直调任务没有排队
    展示语义，个人工具可接受），与 jobs.submit 任务共享同一池上限。
    """
    sem = _pool(name)
    sem.acquire()
    try:
        yield
    finally:
        sem.release()


def _run(job_id: str, fn, resources: tuple) -> None:
    # 排队获取资源池（DECISION-13）：阻塞在任务自己的线程里，不占 HTTP/调度线程
    sems = [_pool(r) for r in sorted(resources)]
    for s in sems:
        s.acquire()
    _local.job_id = job_id
    try:
        with _lock:
            _jobs[job_id]["status"] = "running"
            _jobs[job_id]["started"] = time.time()
        result = fn()
        with _lock:
            _jobs[job_id].update(status="done", result=str(result), finished=time.time())
    except Exception as e:
        log.exception("任务 %s 失败", _jobs.get(job_id, {}).get("name", job_id))
        with _lock:
            _jobs[job_id].update(status="error", error=str(e), finished=time.time())
    except BaseException as e:  # 兜底（L2C-4）：不留永久 running/同名锁死；资源池由 finally 归还
        log.error("任务 %s 因非常规异常终止: %s: %s", _jobs.get(job_id, {}).get("name", job_id),
                  type(e).__name__, e)
        with _lock:
            _jobs[job_id].update(status="error", error=f"{type(e).__name__}: {e}", finished=time.time())
    finally:
        _local.job_id = None
        for s in reversed(sems):
            s.release()
        _save_job_run(job_id)


def report(total=None, done=None, failed=None, current_label=None, failures=None,
           skipped=None) -> None:
    """任务内部进度上报（DECISION-12）：只作用于「当前线程对应的任务」。

    三处调用：scheduler.run_daily_cycle（日循环逐只）、批量分析任务体、
    scanner.analyze_top（精选逐只）。不在任务线程中（直接调用/旧测试）静默跳过。
    failures 为全量失败清单（[{symbol, name, reason}]），每次整体替换。
    skipped（DECISION-14）：行级幂等跳过数（当日已分析），与 done（成功）/failed（失败）
    分开计数——done+skipped+failed=total 闭合；不传则沿用原值（旧调用方不受影响）。
    """
    job_id = getattr(_local, "job_id", None)
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        p = job["progress"] or {"total": 0, "done": 0, "failed": 0, "skipped": 0,
                                "current_label": "", "failures": []}
        if total is not None:
            p["total"] = total
        if done is not None:
            p["done"] = done
        if failed is not None:
            p["failed"] = failed
        if skipped is not None:
            p["skipped"] = skipped
        if current_label is not None:
            p["current_label"] = current_label
        if failures is not None:
            p["failures"] = failures
        job["progress"] = p


def classify_error(text: str | None) -> str:
    """异常文本 → 人话分类（DECISION-12）：不拼原始异常，前端 toast/失败清单直接展示。

    映射：同股冲突 / 超时 / 限流429 / 行情缺失 / 未配置 / 其他。只看类型特征词，不暴露堆栈。
    """
    s = text or ""
    low = s.lower()
    if "正由「" in s or "同股" in s or "分析冲突" in s:  # L2C-5：同股占用冲突单独归类，不再落"模型异常"
        return "任务冲突（该股已在其他任务中分析，稍后重试即可）"
    if "timeout" in low or "timed out" in low or "超时" in s:
        return "分析超时（模型长时间未返回，可稍后重试）"
    if "429" in low or "rate limit" in low or "too many requests" in low:
        return "接口限流（429，建议分批分析、稍后再试）"
    if "行情" in s or "k线" in low or "kline" in low:
        return "行情数据获取失败（行情源暂不可用）"
    if "api key" in low or "未配置" in s:
        return "模型未配置（缺少 API Key）"
    return "分析失败（模型或服务异常）"


def _trim_failures(fails: list) -> list:
    """失败清单截断到 MAX_FAILURES 条，尾部补一条「其余 N 条略」（L2C-7）。"""
    if len(fails) <= MAX_FAILURES:
        return list(fails)
    return fails[:MAX_FAILURES] + [{"symbol": "", "name": "其他",
                                    "reason": f"其余 {len(fails) - MAX_FAILURES} 条略"}]


def try_acquire_symbol(symbol: str, owner: str) -> bool:
    """同股互斥登记（DECISION-13）：批量内逐只与单股分析共享；已被占用返回 False。"""
    with _lock:
        if symbol in _sym_locks:
            return False
        _sym_locks[symbol] = owner
        return True


def release_symbol(symbol: str, owner: str) -> None:
    """释放同股互斥登记（只允许占用者本人释放，防误删他人的锁）。"""
    with _lock:
        if _sym_locks.get(symbol) == owner:
            del _sym_locks[symbol]


def symbol_owner(symbol: str) -> str | None:
    """该股当前被谁占用（None=空闲）；单股分析路由提交前用它给出即时提示。"""
    with _lock:
        return _sym_locks.get(symbol)


def _queue_ahead(job: dict) -> int:
    """排队位次（DECISION-13）：同资源池中先提交且未结束的任务数 − 池容量，最小 0。

    例：llm 池 2，已有 2 个 llm 任务在跑，本任务排队 → 前面还有 0+1=……即
    ahead=2、cap=2 → 0（排下一个，即将运行）；再提交一个 llm 任务 → ahead=3 → 1。
    """
    res = set(job.get("resources") or ())
    if not res:
        return 0
    with _lock:
        ahead = sum(
            1 for j in _jobs.values()
            if j["id"] != job["id"] and res & set(j.get("resources") or ())
            and (j["status"] == "running" or (j["status"] == "queued" and j["created"] <= job["created"]))
        )
    cap = min((_pool_sizes.get(r, 1) for r in res), default=1)
    return max(ahead - cap, 0)


def get(job_id: str) -> dict | None:
    with _lock:
        return dict(_jobs.get(job_id)) if job_id in _jobs else None


def find_running(name: str) -> dict | None:
    with _lock:
        for j in _jobs.values():
            if j["name"] == name and j["status"] in ("queued", "running"):
                return dict(j)
    return None


def count_queued(name: str) -> int:
    """同名任务排队中的个数（L4C-5）：批量防刷屏堆积——已有同名排队的提交改为拒绝。

    「排队而非拒绝」的边界：第一个排队可以（等 running 让位），排队≥1 后新提交拒绝，
    防止连点把同一批任务堆成串行长队。
    """
    with _lock:
        return sum(1 for j in _jobs.values() if j["name"] == name and j["status"] == "queued")


def _save_job_run(job_id: str) -> None:
    """任务结束落库（DECISION-12）：只记带进度的批量/日循环类任务，页面晚开可补看。

    服务重启丢任务的可接受语义不变——本表只记结果，不用于恢复。落库失败只告警，
    不影响任务本身。
    """
    try:
        with _lock:
            j = _jobs.get(job_id) or {}
            progress = j.get("progress")
            if not progress or not progress.get("total"):
                return  # 单股分析等无进度任务不落库（结果经 toast 即时可见）
            started = j.get("started")
            finished = j.get("finished")
            fmt = lambda ts: datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else None
            row = {
                "name": j["name"], "status": j["status"],
                "total": int(progress.get("total") or 0), "done": int(progress.get("done") or 0),
                "failed": int(progress.get("failed") or 0),
                "failures": dumps(_trim_failures(progress.get("failures") or [])),  # L2C-7 上限
                "result": j.get("result"),
                "error_kind": classify_error(j.get("error")) if j["status"] == "error" else None,
                "started_at": fmt(started), "finished_at": fmt(finished),
            }
        with get_db() as db:
            db.execute(
                """INSERT INTO job_runs
                   (name, status, total, done, failed, failures, result, error_kind, started_at, finished_at)
                   VALUES (:name, :status, :total, :done, :failed, :failures, :result, :error_kind, :started_at, :finished_at)""",
                row,
            )
    except Exception as e:
        log.warning("job_runs 落库失败（不影响任务本身）: %s", e)


def last_run() -> dict | None:
    """最近一次批量/日循环结果（DECISION-12 落库补看）；无表/无记录返回 None。"""
    try:
        with get_db() as db:
            row = db.execute("SELECT * FROM job_runs ORDER BY id DESC LIMIT 1").fetchone()
    except Exception:
        return None
    if row is None:
        return None
    r = dict(row)
    try:
        r["failures"] = loads(r.get("failures")) or []
    except Exception:
        r["failures"] = []
    return r


def summary() -> dict:
    """给前端轮询的状态：运行中（含结构化进度与排队位次）+ 最近完成（3 分钟内）
    + 最近一次批量/日循环结果（落库，DECISION-12 补看）。"""
    now = time.time()
    with _lock:
        jobs = sorted(_jobs.values(), key=lambda j: j["created"], reverse=True)
    running, recent_done = [], []
    for j in jobs:
        progress = j.get("progress")
        if j["status"] in ("queued", "running"):
            entry = {"name": j["name"], "status": j["status"], "created": j["created"]}
            if progress:
                entry["progress"] = {**progress, "failures": _trim_failures(progress.get("failures") or [])}
            if j["status"] == "queued":
                entry["queue_ahead"] = _queue_ahead(j)
            running.append(entry)
        elif j["status"] in ("done", "error") and now - (j.get("finished") or 0) < 180:
            entry = {
                "name": j["name"], "status": j["status"],
                "result": j["result"], "error": j["error"], "finished": j["finished"],
            }
            if progress:
                entry["progress"] = {**progress, "failures": _trim_failures(progress.get("failures") or [])[:10]}
            if j["status"] == "error":
                entry["error_kind"] = classify_error(j.get("error"))
            recent_done.append(entry)
    return {"running": running[:5], "recent_done": recent_done[:5], "last_run": last_run()}
