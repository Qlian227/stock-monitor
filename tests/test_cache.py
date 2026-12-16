"""缓存单飞 + 负缓存测试（加载慢治理）：外网源抖动时不重复构建、不轰炸重试。"""
import threading
import time

import pytest

from stock_monitor import cache


@pytest.fixture(autouse=True)
def _clear_cache():
    cache._cache.clear()
    yield
    cache._cache.clear()


def test_cached_singleflight_concurrent_build_once():
    calls = {"n": 0}

    def slow():
        calls["n"] += 1
        time.sleep(0.15)
        return 42

    results = []
    threads = [threading.Thread(target=lambda: results.append(cache.cached("k1", 60, slow)))
               for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert calls["n"] == 1  # 并发未命中只构建一次
    assert results == [42] * 5


def test_cached_fallback_negative_cache_suppresses_retries():
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise RuntimeError("source down")

    first = cache.cached_fallback("k2", 60, boom, lambda: {"empty": True})
    second = cache.cached_fallback("k2", 60, boom, lambda: {"empty": True})
    assert first == {"empty": True} and second == {"empty": True}
    assert calls["n"] == 1  # 负缓存窗口内不重调故障源
    assert cache.peek("k2") is None  # 负缓存窗口 peek 视为未就绪（骨架路径）


def test_cached_none_value_is_cached_not_rebuilt():
    calls = {"n": 0}

    def none_fn():
        calls["n"] += 1
        return None

    assert cache.cached("k3", 60, none_fn) is None
    assert cache.cached("k3", 60, none_fn) is None
    assert calls["n"] == 1


def test_peek_stale_returns_expired_value():
    cache.store("stale1", 60, {"v": 1})
    # 手工置为过期：peek 返回 None（骨架触发条件），peek_stale 仍返回旧值供展示
    ts, ttl, val = cache._cache["stale1"]
    cache._cache["stale1"] = (ts - ttl - 1, ttl, val)
    assert cache.peek("stale1") is None
    assert cache.peek_stale("stale1") == {"v": 1}


def test_bounded_lifetime_of_distinct_keys(monkeypatch):
    monkeypatch.setattr(cache, "_CAPACITY", 32, raising=False)
    for i in range(90):
        assert cache.cached(f"stock:{i}", 300, lambda: i)==i
    assert len(cache._cache)<=32
    assert len(cache._locks)<10
    assert cache.peek("stock:89")==89
    assert cache.peek("stock:0") is None
    cache.store("stock:66",300,100)
    for i in range(20):
        cache.store(f"fresh:{i}", 300, i)
    assert cache.peek("stock:66")==100


def test_page_workers_are_bounded(monkeypatch):
    from stock_monitor.web import live
    from threading import Event
    import time
    monkeypatch.setattr(live,"_MAX_TASKS",2,raising=False)
    release=Event()
    entered=[]
    def acquire(key):
        entered.append(key)
        release.wait(1)
        cache.store(key,60,key)

    try:
        for key in ("limit:one","limit:two","limit:three"):
            assert live.read(key, lambda key=key:acquire(key))[1]=="loading"
        time.sleep(.02)
        assert len(entered)==2
    finally:
        release.set()
    for _ in range(100):
        if not any(k.startswith("limit:") for k in live._active):
            break
        time.sleep(.005)
    assert cache.peek("limit:one") and not cache.peek("limit:three")


def test_expired_snapshot_is_visible_during_one_refresh_then_replaced(monkeypatch):
    from threading import Event
    from time import sleep
    entered, release = Event(), Event()
    def update():
        entered.set()
        release.wait(2)
        return {"value": 2}
    original={"value":1}
    cache.store("market",120, original)
    ts, ttl, value=cache._cache["market"]
    cache._cache["market"]=(ts-121,ttl,value)
    try:
        assert cache.snapshot("market",120,update,grace=30) is original
        assert entered.wait(1)
        assert cache.peek("market") is original
        assert cache.snapshot("market",120,lambda:pytest.fail("只允许一次更新"),grace=30) is original
    finally:
        release.set()
    for _ in range(100):
        if cache.peek("market") != original:
            break
        sleep(.005)
    assert cache.peek("market")=={"value":2}


def test_past_grace_requires_verified_source_and_respects_cooldown():
    def offline():
        raise ValueError("offline")
    cache.store("late",120, "过期")
    ts, ttl, value=cache._cache["late"]
    cache._cache["late"]=(ts-151,ttl,value)
    assert cache.snapshot("late",120,offline,grace=30) is None
    assert cache.failed("late")
    assert cache.snapshot("late",120,lambda:pytest.fail("不应重复打故障源"),grace=30) is None
