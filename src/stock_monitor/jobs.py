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
import re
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
            # 同步与全市场扫描共用日线写入路径。两端同时提交时也要在同一把锁内判定。
            daily = ("日线同步", "抄底全市场扫描")
            conflicts = daily if name in daily else (name,)
            for j in _jobs.values():
                if j["name"] in conflicts and j["status"] in ("queued", "running"):
                    return None
        job_id = uuid.uuid4().hex[:8]
        _jobs[job_id] = {
            "id": job_id, "name": name, "status": "queued",
            "created": time.time(), "result": None, "error": None,
            "cancellable": name.startswith(("analyze:", "bottom-analyze:", "试跑分析:", "ai-repair:"))
                           or name in ("批量分析", "LLM精选"),
            "resources": tuple(resources), "progress": None,
            "started": None, "finished": None,
            "_account": str(get_settings().db_path),
        }
    try:
        threading.Thread(target=_run, args=(job_id, fn, tuple(resources)), daemon=True).start()
    except RuntimeError:
        # 线程资源耗尽时释放刚登记的任务，避免界面永久排队。
        with _lock:
            _jobs.pop(job_id, None)
        raise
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


class Cancelled(BaseException):
    """穿过批量任务的单股异常处理，释放资源并停止后续股票。"""


def cancel(job_id):
    with _lock:
        job = _jobs.get(job_id)
        if not job or job.get("_account") != str(get_settings().db_path):
            return False
        if not job.get("cancellable") or job["status"] not in ("running", "queued"):
            return False
        job["cancel_requested"] = True
        return True


def check_cancel():
    with _lock:
        if _jobs.get(getattr(_local, "job_id", None), {}).get("cancel_requested"):
            raise Cancelled()


def in_job():
    return bool(getattr(_local, "job_id", None))


def link_depth(analysis_id, queued):
    """独立记录子任务入口，正式结果已保存并不代表研判通过。"""
    with _lock:
        job = _jobs.get(getattr(_local, "job_id", None))
        if job and job["name"].startswith("analyze:") and type(analysis_id) is int and analysis_id > 0:
            job.update(depth_id=analysis_id, depth_queued=bool(queued))


def mark_partial(analysis_id):
    with _lock:
        job = _jobs.get(getattr(_local,"job_id",None))
        if job and job["name"].startswith(("analyze:", "bottom-analyze:")):
            job["quality"] = "partial"
            if type(analysis_id) is int and analysis_id>0:
                job["analysis_id"] = analysis_id


def stage(label, limit):
    with _lock:
        job = _jobs[_local.job_id]
        job.update(stage=label, limit=limit)


def begin_save():
    with _lock:
        job = _jobs[_local.job_id]
        if job.get("cancel_requested"):
            raise Cancelled()
        if job["name"].startswith(("analyze:", "bottom-analyze:", "ai-repair:")):
            job["cancellable"] = False
        job["stage"] = "正在保存只读复核资料" if job["name"].startswith("ai-repair:") else "正在保存分析结果"


def _run(job_id: str, fn, resources: tuple) -> None:
    # 排队获取资源池（DECISION-13）：阻塞在任务自己的线程里，不占 HTTP/调度线程
    sems = [_pool(r) for r in sorted(resources)]
    acquired = []
    _local.job_id = job_id
    try:
        for sem in sems:
            while not sem.acquire(timeout=.15):
                check_cancel()
            acquired.append(sem)
        check_cancel()
        with _lock:
            _jobs[job_id]["status"] = "running"
            _jobs[job_id]["started"] = time.time()
        result = fn()
        with _lock:
            _jobs[job_id].update(status="done", result=str(result), finished=time.time())
    except Cancelled:
        with _lock:
            _jobs[job_id].update(status="cancelled", finished=time.time())
    except Exception as e:
        log.exception("任务 %s 失败", _jobs.get(job_id, {}).get("name", job_id))
        with _lock:
            job = _jobs[job_id]
            job.update(status="error", error=str(e), finished=time.time())
            for field in ("draft_key", "quality_key"):
                key = getattr(e, field, None)
                if isinstance(key, str) and re.fullmatch("[a-f0-9]{32}", key):
                    job[field] = key
    except BaseException as e:  # 兜底（L2C-4）：不留永久 running/同名锁死；资源池由 finally 归还
        log.error("任务 %s 因非常规异常终止: %s: %s", _jobs.get(job_id, {}).get("name", job_id),
                  type(e).__name__, e)
        with _lock:
            _jobs[job_id].update(status="error", error=f"{type(e).__name__}: {e}", finished=time.time())
    finally:
        _local.job_id = None
        for s in reversed(acquired):
            s.release()
        _save_job_run(job_id)


def report(total=None, done=None, failed=None, current_label=None, failures=None,
           skipped=None, partial=None) -> None:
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
        if partial:
            p["partial"] = partial
            job["quality"] = "partial"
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
    if s == "深度研判未发布，正式判断未改变":
        return "深度研判未发布，正式判断未改变，可查看研判详情"
    if "正由「" in s or "同股" in s or "分析冲突" in s:  # L2C-5：同股占用冲突单独归类，不再落"模型异常"
        return "任务冲突（该股已在其他任务中分析，稍后重试即可）"
    if "timeout" in low or "timed out" in low or "超时" in s:
        return "分析超时（数据源或模型响应过慢，已停止本次分析）"
    if "证据不足" in s:
        return "证据不足，已暂缓判断，未纳入复盘"
    if "模型接口连接失败" in s:
        return "模型接口连接失败，请检查服务地址和网络"
    if "模型服务鉴权失败" in s:
        return "模型服务鉴权失败，请检查凭证或访问权限"
    if "未自动降级" in s:
        return "模型未接受结构化输出，请检查系统设置。未自动降级重试"
    if "字段修复未完成" in s:
        return "字段修复未完成，请在原记录查看状态"
    # 仅映射已知字段，避免把模型响应、密钥或其它异常文本带入任务提示。
    if "证据校验失败" in s:
        from .ai_facts import FIELDS
        for field in FIELDS.values():
            for reason in ("引用不存在或方向不符的证据", "重复引用同一证据",
                           "未在依据中引用两项已核实的数值", "与前后判断不符", "缺少可验证的价格比较",
                           "缺少与观点匹配的证据", "超过证据引用上限"):
                if field + reason in s:
                    return field + reason + "，未生成正式判断"
    if "模型 JSON 结构不合规" in s:
        from .ai_facts import FIELDS
        for key, title in FIELDS.items():
            if key in s.split("结构不合规", 1)[1].strip().split(", "):
                return f"模型返回的{title}结构不合规，未生成正式判断"
    if "confidence 使用了字符串" in s:
        return "模型置信度不能使用字符串，应为 0 至 1 的 JSON 数字" + ("。已保留待修复草稿" if "已保留待修复草稿" in s else "")
    if "字段缺口同时伴有未核实的资金说法" in s:
        return "置信度或判断变化依据未通过，资金表述也待核实，未生成正式判断"
    if "的事实引用无效或与原始目录不符" in s:
        return "事实引用未通过，请查看对应字段和指标"
    if "模型 JSON 结构不合规" in s and "confidence" not in low and "change_reason" not in low:
        return "模型 JSON 格式不合规，未生成正式判断"
    gaps = []
    if "confidence" in low or "置信度" in s:
        issue = next((detail for detail in (
            "缺失", "为空", "数值超出范围", "字符串数值越界或缺少百分号", "字符串格式不明确",
            "布尔值不合法", "类型不合法",
        ) if f"confidence {detail}" in low), "缺失或格式不合规")
        gaps.append(f"模型置信度{issue}")
    if "未说明结论变化" in s or "change_reason" in low:
        gaps.append("未说明结论变化的依据")
    if gaps:
        return "，".join(gaps) + ("。已保留待修复草稿" if "已保留待修复草稿" in s else "")
    if "报价、均线数值或高低关系与行情不符" in s:
        return "报价、均线数值或高低关系与行情不符，请查看核验详情"
    if "证据校验失败" in s:
        for reason in (
            "工具调用编号重复", "查询工具参数不合规", "研究阶段未返回有效要点",
            "缺少结构化提交", "提交次数超过一次", "提交同时包含正文", "结构化提交必须独立且唯一", "结构化提交格式异常",
            "缺少已有持仓的应对动作", "缺少不同依据、风险、结论或反向证据", "缺少分周期方向",
            "引用的数值与行情不符或少于两项", "正文未引用两项已核实的数值", "失效价缺失或已经满足",
            "非买入判断包含入场条件或仓位", "空仓却给出了持仓动作", "买入触发价、失效价或持仓动作矛盾", "入场条件的价格已经满足", "买入缺少合规的仓位系数或周期",
        ):
            if reason in s:
                return "证据校验失败，" + reason
        return "证据校验失败，未生成正式判断"
    if "日线尚未发布" in s:
        return "最新收盘日线文件暂未发布，请查看系统设置中的同步状态"
    if "日线源限流" in s:
        return "日线源限流，已保存通过校验的文件，稍后可在系统设置继续同步"
    if "日线" in s:
        return "日线尚未同步完整，请查看系统设置中的数据状态"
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
            if j.get("_account") != str(get_settings().db_path):
                return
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
                "partial": int(progress.get("partial") or 0),
                "failures": dumps(_trim_failures(progress.get("failures") or [])),  # L2C-7 上限
                "result": j.get("result"),
                "error_kind": classify_error(j.get("error")) if j["status"] == "error" else None,
                "started_at": fmt(started), "finished_at": fmt(finished),
            }
        with get_db() as db:
            db.execute(
                """INSERT INTO job_runs
                   (name, status, total, done, failed, partial, failures, result, error_kind, started_at, finished_at)
                   VALUES (:name, :status, :total, :done, :failed, :partial, :failures, :result, :error_kind, :started_at, :finished_at)""",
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
        account = str(get_settings().db_path)
        jobs = sorted((j for j in _jobs.values() if j.get("_account") == account),
                      key=lambda j: j["created"], reverse=True)
    running, recent_done = [], []
    for j in jobs:
        progress = j.get("progress")
        if j["status"] in ("queued", "running"):
            entry = {"name": j["name"], "status": j["status"], "created": j["created"]}
            if j.get("cancellable") or j.get("stage"):
                entry.update(id=j["id"], cancellable=j.get("cancellable"),
                             stopping=j.get("cancel_requested", False), stage=j.get("stage"),
                             elapsed=int(now - (j["started"] or j["created"])), limit=j.get("limit"))
            if progress:
                entry["progress"] = {**progress, "failures": _trim_failures(progress.get("failures") or [])}
            if j["status"] == "queued":
                entry["queue_ahead"] = _queue_ahead(j)
            running.append(entry)
        elif j["status"] in ("done", "error", "cancelled") and now - (j.get("finished") or 0) < 180:
            entry = {
                "id": j["id"], "name": j["name"], "status": j["status"],
                "result": j["result"], "finished": j["finished"],
            }
            if progress:
                entry["progress"] = {**progress, "failures": _trim_failures(progress.get("failures") or [])[:10]}
            if j["status"] == "error":
                entry["error_kind"] = classify_error(j.get("error"))
                for field in ("draft_key", "quality_key"):
                    if j.get(field):
                        entry[field] = j[field]
            if j["status"] == "done" and j.get("quality") == "partial":
                entry.update(quality="partial",analysis_id=j.get("analysis_id"))
            if j["status"]=="done" and j.get("depth_id"):
                entry.update(depth_id=j["depth_id"],depth_queued=j["depth_queued"])
            recent_done.append(entry)
    return {"running": running, "recent_done": recent_done[:5], "last_run": last_run()}
