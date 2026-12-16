"""页面只读缓存。每个独立数据块最多有一个后台任务，互不等待。"""

import logging
import threading

from .. import cache

log = logging.getLogger(__name__)
_active: set[str] = set()
_lock = threading.Lock()
_MAX_TASKS = 16


def read(key: str, populate):
    """populate 自行填充 key（可复用分析链路的缓存）。返回值及页面加载状态。"""

    def run():
        pending = False
        try:
            if cache.peek(key) is None:
                result = populate()
                pending = isinstance(result, dict) and bool(result.get("pending"))
        except Exception as exc:
            log.warning("后台加载 %s 失败: %s", key, exc)
        finally:
            if not pending and cache.peek(key) is None and not cache.failed(key):
                cache.store("retry:" + key, 30, True)
            with _lock:
                _active.discard(key)

    with _lock:
        value = cache.peek(key)
        if value is not None:
            return value, "ready"
        if cache.failed(key) or cache.peek("retry:" + key):
            return None, "failed"
        if key not in _active and len(_active) < _MAX_TASKS:
            _active.add(key)
            try:
                threading.Thread(target=run, name=f"page-{key}", daemon=True).start()
            except RuntimeError:
                _active.discard(key)
                return None, "failed"
    return None, "loading"
