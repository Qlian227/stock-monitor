"""单股分析隔离执行。父进程独占结果写入权，终止时清理整个抓取进程组。"""

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

LIMIT = 90
_events = None


def stage(label):
    if _events:
        print(json.dumps({"stage": label}), file=_events, flush=True)


def heartbeat(diagnostics):
    """保留最近一次安全进度，供超时或进程提前退出时记录，子进程不写数据库。"""
    if _events:
        print(json.dumps({"progress": diagnostics}, allow_nan=False), file=_events, flush=True)


def _failure(exc):
    from . import ai_contract, analyzer

    error = ai_contract.safe_error(exc)
    return {
        "error": str(error),
        "service": isinstance(error, analyzer.LLMServiceError),
        "model": error.model,
        "draft": error.draft,
        "normalized": error.normalizations,
        "diagnostics": error.diagnostics or {"stage": "prepare"},
    }


def _restore(event):
    from . import analyzer

    error = (analyzer.LLMServiceError if event.get("service") else analyzer.LLMError)(event["error"])
    error.model = event.get("model", "")
    error.diagnostics = event.get("diagnostics")
    error.draft = event.get("draft")
    error.normalizations = event.get("normalized", [])
    return error


def _finish(proc, reader):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError as denied:
        # macOS 对处在退出过程的进程组也可能暂报 EPERM，poll 仍会显示存活。
        if proc.poll() is None:
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                # 无权终止进程组时仍尝试单独终止组长，保留原权限错误。
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                reader.join(timeout=0.5)
                if not reader.is_alive():
                    proc.stdout.close()
                raise denied from None
    proc.wait()
    reader.join()
    proc.stdout.close()


def run(symbol, version, evidence, strategy_dir, limit=LIMIT):
    from . import jobs
    from .config import get_settings

    jobs.check_cancel()
    jobs.stage(f"{symbol} · 准备分析", limit)
    start = time.monotonic()
    deadline = start + limit
    progress = {"stage": "prepare", "calls": 0}
    env = dict(
        os.environ,
        DB_PATH=str(Path(get_settings().db_path).resolve()),
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
    )
    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "stock_monitor.analysis_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    messages = queue.Queue()

    def read():
        try:
            for line in proc.stdout:
                messages.put(line)
        finally:
            messages.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        with proc.stdin:
            json.dump([symbol, version, evidence, str(strategy_dir)], proc.stdin)
        while True:
            jobs.check_cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                error = TimeoutError(f"{symbol} 分析超过 {limit} 秒，已停止（超时）")
                error.analysis_progress = dict(progress, elapsed_ms=int(1000 * (time.monotonic() - start)))
                raise error
            try:
                line = messages.get(timeout=min(0.15, remaining))
            except queue.Empty:
                continue
            if line is None:
                from .decision import LLMError

                error = LLMError("分析进程异常退出，未生成判断")
                error.diagnostics = dict(progress, elapsed_ms=int(1000 * (time.monotonic() - start)))
                error.model = progress.get("model", "")
                raise error
            event = json.loads(line)
            if "progress" in event:
                progress = event["progress"]
            elif "stage" in event:
                jobs.stage(f"{symbol} · " + event["stage"], limit)
            elif "error" in event:
                raise _restore(event)
            else:
                return event["record"]
    finally:
        _finish(proc, reader)


if __name__ == "__main__":
    # 独立管道，避免第三方库在 stdout 打印的文本混入协议。
    _events = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.modules["stock_monitor.analysis_worker"] = sys.modules[__name__]
    try:
        from . import analyzer

        symbol, version, evidence, folder = json.load(sys.stdin)
        analyzer.STRATEGY_DIR = Path(folder)
        result = analyzer._prepare_analysis(symbol, version, evidence)
        data = json.dumps({"record": result})
    except Exception as exc:
        data = json.dumps(_failure(exc), allow_nan=False)
    print(data, file=_events, flush=True)
    os._exit(0)
