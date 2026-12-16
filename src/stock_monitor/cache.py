"""极简 TTL 内存缓存：个人工具单进程使用，够用即可。

并发纪律（2026-12-10 加载慢治理）：cached() 用 per-key 锁做 singleflight，
同一 key 并发未命中时只构建一次、其余线程等待复用结果，避免冷启动/预热时
多线程重复拉同一个外网源；cached_fallback() 在构建失败时写入短 TTL 负缓存
标记，负缓存窗口内直接返回 fallback 不再重试外网——东财等源抖动时页面
先降级渲染，而不是每次请求都付出整条超时重试链（最坏数十秒）。
"""
import logging
import threading
import time
from weakref import WeakValueDictionary

log = logging.getLogger(__name__)
_cache: dict[str, tuple[float, float, object]] = {}
_CAPACITY = 1024
_next_prune = 0.0
_locks = WeakValueDictionary()
_locks_guard = threading.Lock()
_NEGATIVE = object()  # 负缓存标记值：窗口内视为「源故障中」
_MISS = object()  # 内部探查哨兵：区分「未命中」与「命中但值为 None」


def _key_lock(key: str) -> threading.Lock:
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _locks[key] = lock
        return lock


def _fresh(key: str):
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < hit[1]:
        return hit[2]
    return _MISS


def cached(key: str, ttl: float, fn):
    """命中返回缓存值，否则执行 fn() 并写入。ttl 以写入时为准（读时传入的同 key 新 ttl 在旧值过期前不生效）。

    同 key 并发未命中时仅一个线程执行 fn()，其余等待后复用结果（singleflight）；
    fn() 抛错直接向调用方抛出（不写负缓存，保持分析链路原有异常语义）。
    """
    hit = _fresh(key)
    if hit is not _MISS and hit is not _NEGATIVE:
        return hit
    with _key_lock(key):
        hit = _fresh(key)
        if hit is not _MISS and hit is not _NEGATIVE:
            return hit
        value = fn()
        store(key, ttl, value)
        return value


def cached_fallback(key: str, ttl: float, fn, fallback, neg_ttl: float = 30.0):
    """带降级的缓存：构建失败时返回 fallback() 并负缓存 neg_ttl 秒。

    fallback 为无参工厂（每次调用返回新对象，避免调用方原地改写共享降级值）。
    负缓存窗口内同 key 直接返回 fallback，不再调用 fn() 轰炸故障源头；
    窗口过期后下次调用自动重试构建。成功结果按 ttl 正常缓存。
    """
    hit = _fresh(key)
    if hit is not _MISS:
        return fallback() if hit is _NEGATIVE else hit
    with _key_lock(key):
        hit = _fresh(key)
        if hit is not _MISS:
            return fallback() if hit is _NEGATIVE else hit
        try:
            value = fn()
        except Exception:
            store(key, neg_ttl, _NEGATIVE)
            return fallback()
        store(key, ttl, value)
        return value


def peek(key: str):
    """只读窥视缓存（不触发构建）。未命中、已过期或处于负缓存窗口返回 None。"""
    hit = _fresh(key)
    return hit if hit is not _MISS and hit is not _NEGATIVE else None


def peek_stale(key: str):
    """读取缓存值（忽略是否过期）：供看板展示旧值等后台刷新（stale-while-revalidate）。
    未命中或处于负缓存窗口返回 None。"""
    hit = _cache.get(key)
    return hit[2] if hit and hit[2] is not _NEGATIVE else None


def store(key: str, ttl: float, value) -> None:
    """直接写入一个已构建的值（供「先构建、合格才缓存」的调用方使用）。"""
    global _next_prune
    stamp = time.monotonic()
    with _locks_guard:
        # 优先清除早已过期的键，给用于页面展示的旧值留 5 分钟宽限。
        if len(_cache) >= _CAPACITY and stamp >= _next_prune:
            _next_prune = stamp + 60
            expired = [k for k, (written, limit, _) in _cache.items() if written + limit + 300 <= stamp]
            for k in expired:
                del _cache[k]
        _cache.pop(key,None)
        if len(_cache) >= _CAPACITY:
            del _cache[next(iter(_cache))]
        _cache[key] = (stamp, ttl, value)


def invalidate(prefix: str = "") -> None:
    """清除缓存（可按 key 前缀）。锁内快照后删除，避免与并发写入竞态 KeyError。"""
    with _locks_guard:
        for key in [k for k in _cache if k.startswith(prefix)]:
            del _cache[key]


def failed(key: str) -> bool:
    """负缓存期间页面显示失败，避免把故障当作仍在加载。"""
    return _fresh(key) is _NEGATIVE


def snapshot(key: str, ttl: float, load, *, grace: float):
    """批量行情更新时短暂沿用上次结果。宽限期基于原始写入时刻，只能使用一次。"""
    def refresh(entry):
        with _key_lock(key):
            if _cache.get(key) is not entry:
                return
            try:
                value = load()
            except Exception as exc:
                log.warning("刷新 %s 未完成，保留原行情至宽限期结束: %s", key, type(exc).__name__)
                return
            with _locks_guard:
                if _cache.get(key) is entry:
                    _cache[key] = (time.monotonic(), ttl, value)

    hit = _fresh(key)
    if hit is not _MISS:
        return None if hit is _NEGATIVE else hit
    with _locks_guard:
        previous = _cache.get(key)
        if previous and previous[2] is not _NEGATIVE and previous[1] == ttl:
            elapsed = time.monotonic() - previous[0]
            if ttl <= elapsed < ttl + grace:
                entry = (previous[0], ttl + grace, previous[2])
                _cache[key] = entry
                threading.Thread(target=refresh,args=(entry,),daemon=True,name=f"refresh-{key}").start()
                return entry[2]
    return cached_fallback(key, ttl, load, lambda: None, neg_ttl=15)
