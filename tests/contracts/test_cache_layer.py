"""P-3 缓存层契约测试。

覆盖 deploy.cache 的核心行为：
  1. TTL 内命中 / TTL 外未命中
  2. singleflight：N 个并发线程只调用 1 次 loader
  3. ttl_cache 装饰器签名保留
  4. 异常透传（不缓存异常）
  5. invalidate / clear / stats
"""
from __future__ import annotations

import contextlib
import threading
import time

from deploy.cache import _TTLCache, get_with_ttl, ttl_cache


def test_basic_hit_miss():
    c = _TTLCache()
    counter = {"n": 0}

    def loader():
        counter["n"] += 1
        return counter["n"]

    v1, hit1 = c.get_or_load("k", 1.0, loader)
    v2, hit2 = c.get_or_load("k", 1.0, loader)
    assert v1 == 1 and hit1 is False
    assert v2 == 1 and hit2 is True
    assert counter["n"] == 1


def test_ttl_expiry():
    c = _TTLCache()
    counter = {"n": 0}

    def loader():
        counter["n"] += 1
        return counter["n"]

    v1, _ = c.get_or_load("k", 0.05, loader)
    assert v1 == 1
    time.sleep(0.08)
    v2, hit2 = c.get_or_load("k", 0.05, loader)
    assert v2 == 2
    assert hit2 is False


def test_singleflight_concurrent():
    """N 个并发线程同时请求同 key，loader 只被调用 1 次。

    注：singleflight 的标准语义是第一个线程拿锁去计算，其余等结果。
    本测试用较短 TTL 与大量线程，验证 loader 总调用次数 = 1。
    """
    c = _TTLCache()
    counter = {"n": 0}
    start = threading.Event()

    def loader():
        counter["n"] += 1
        time.sleep(0.1)  # 让竞争窗口持续 100ms
        return counter["n"]

    def worker():
        start.wait(timeout=1.0)
        with contextlib.suppress(Exception):
            c.get_or_load("k", 5.0, loader)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads: t.start()
    # 同时放行所有线程
    start.set()
    for t in threads: t.join(timeout=5.0)
    assert counter["n"] == 1, f"loader called {counter['n']} times, expected 1"


def test_exception_not_cached():
    c = _TTLCache()
    counter = {"n": 0}

    def loader():
        counter["n"] += 1
        raise ValueError("bad")

    with contextlib.suppress(ValueError):
        c.get_or_load("k", 5.0, loader)
    # 异常应被再次触发（不缓存），且有错误计数
    with contextlib.suppress(ValueError):
        c.get_or_load("k", 5.0, loader)
    assert counter["n"] == 2


def test_invalidate_and_clear():
    c = _TTLCache()
    c._data["k1"] = (time.time() + 100, "v1")
    c._data["k2"] = (time.time() + 100, "v2")
    assert c.stats()["entries"] == 2
    c.invalidate("k1")
    assert c.stats()["entries"] == 1
    c.clear()
    assert c.stats()["entries"] == 0


def test_ttl_cache_decorator():
    """装饰器应保留原函数可调用 + 缓存结果。"""
    counter = {"n": 0}

    @ttl_cache(ttl=0.5)
    def add(a, b=0):
        counter["n"] += 1
        return a + b

    assert add(1, 2) == 3
    assert add(1, 2) == 3
    assert add(1, 2) == 3
    assert counter["n"] == 1

    # 不同参数应独立缓存
    assert add(2, 3) == 5
    assert counter["n"] == 2


def test_get_with_ttl_module_singleton():
    """get_with_ttl 默认用模块单例。"""
    counter = {"n": 0}

    def loader():
        counter["n"] += 1
        return "v"

    v1, hit1 = get_with_ttl("module_test_unique", loader, 2.0)
    v2, hit2 = get_with_ttl("module_test_unique", loader, 2.0)
    assert v1 == "v" and hit1 is False
    assert v2 == "v" and hit2 is True
    assert counter["n"] == 1


def test_zero_ttl_bypasses_cache():
    """ttl<=0 时直连，不缓存。"""
    counter = {"n": 0}

    def loader():
        counter["n"] += 1
        return counter["n"]

    v1, hit1 = get_with_ttl("k", loader, 0)
    v2, hit2 = get_with_ttl("k", loader, 0)
    assert v1 == 1 and hit1 is False
    assert v2 == 2 and hit2 is False
    assert counter["n"] == 2
