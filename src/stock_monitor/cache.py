"""极简 TTL 内存缓存：个人工具单进程使用，够用即可。"""
import time

_cache: dict[str, tuple[float, object]] = {}


def cached(key: str, ttl: float, fn):
    """命中返回缓存值，否则执行 fn() 并写入。"""
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < ttl:
        return hit[1]
    value = fn()
    _cache[key] = (time.monotonic(), value)
    return value


def invalidate(prefix: str = "") -> None:
    """清除缓存（可按 key 前缀）。"""
    for key in [k for k in _cache if k.startswith(prefix)]:
        del _cache[key]
