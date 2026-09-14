"""极简 TTL 内存缓存：个人工具单进程使用，够用即可。"""
import time

_cache: dict[str, tuple[float, float, object]] = {}


def cached(key: str, ttl: float, fn):
    """命中返回缓存值，否则执行 fn() 并写入。ttl 以写入时为准（读时传入的同 key 新 ttl 在旧值过期前不生效）。"""
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < hit[1]:
        return hit[2]
    value = fn()
    _cache[key] = (time.monotonic(), ttl, value)
    return value


def peek(key: str):
    """只读窥视缓存（不触发构建）。未命中或已过期返回 None。"""
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < hit[1]:
        return hit[2]
    return None


def invalidate(prefix: str = "") -> None:
    """清除缓存（可按 key 前缀）。"""
    for key in [k for k in _cache if k.startswith(prefix)]:
        del _cache[key]
