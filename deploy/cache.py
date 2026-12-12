"""P-3: 进程内 TTL 缓存（统一缓存层）。

设计目标:
  - 极简、零依赖
  - 线程安全（每 key 一锁避免击穿）
  - TTL 到期 lazy evict（无后台线程）
  - singleflight：N 个并发同时只有一个真实调用，其它等结果
  - 提供 metrics hook（hit / miss / lock_skip / error）

公开 API:
    ttl_cache(key, ttl=60)
        → context manager 风格的装饰器。
    get_with_ttl(cache_key, loader, ttl, metrics=None)
        → 单次调用入口；返回 (value, was_hit)。

用法:
    from deploy.cache import ttl_cache

    @ttl_cache(ttl=10)
    def _latest_snapshot(prefix: str) -> tuple:
        ...

    # 或者单次调用
    from deploy.cache import get_with_ttl
    val, hit = get_with_ttl(
        'k', lambda: expensive(), ttl=5,
        metrics=metrics_dict_or_none,
    )
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any


class _TTLCache:
    """线程安全 + singleflight 的进程内 TTL 缓存。"""

    def __init__(self) -> None:
        self._data: dict[str, tuple[float, Any]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._meta_lock = threading.Lock()

    def get_or_load(self, key: str, ttl: float,
                    loader: Callable[[], Any],
                    metrics: dict | None = None) -> tuple[Any, bool]:
        now = time.time()
        ent = self._data.get(key)
        if ent is not None and ent[0] > now:
            if metrics is not None:
                metrics['hit'] = metrics.get('hit', 0) + 1
            return ent[1], True

        # singleflight：每 key 独立锁，避免击穿
        lock = self._lock_for(key)
        with lock:
            # 二次检查（拿锁期间可能已被填）
            ent = self._data.get(key)
            if ent is not None and ent[0] > time.time():
                if metrics is not None:
                    metrics['hit'] = metrics.get('hit', 0) + 1
                return ent[1], True
            try:
                value = loader()
            except Exception:
                if metrics is not None:
                    metrics['error'] = metrics.get('error', 0) + 1
                raise
            self._data[key] = (time.time() + max(ttl, 0), value)
            if metrics is not None:
                metrics['miss'] = metrics.get('miss', 0) + 1
            return value, False

    def invalidate(self, key: str) -> None:
        self._data.pop(key, None)

    def clear(self) -> None:
        self._data.clear()

    def stats(self) -> dict:
        live = sum(1 for exp, _ in self._data.values() if exp > time.time())
        return {'entries': len(self._data), 'live': live}

    def _lock_for(self, key: str) -> threading.Lock:
        with self._meta_lock:
            lk = self._locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._locks[key] = lk
            return lk


# 模块级单例（绝大多数场景够用；测试时可清空）
_default = _TTLCache()


def get_default() -> _TTLCache:
    return _default


def get_with_ttl(key: str, loader: Callable[[], Any], ttl: float,
                 cache: _TTLCache | None = None,
                 metrics: dict | None = None) -> tuple[Any, bool]:
    """单次缓存读入口。

    Args:
        key: 缓存键
        loader: 未命中时调用的无参可调用
        ttl: 有效期（秒）；<=0 等于直连
        cache: 可注入自定义缓存实例（默认模块单例）
        metrics: 可选 dict，hit/miss/error 计数
    """
    if ttl <= 0:
        value = loader()
        return value, False
    c = cache if cache is not None else _default
    return c.get_or_load(key, ttl, loader, metrics=metrics)


def ttl_cache(ttl: float, key_fn: Callable[..., str] | None = None,
              cache: _TTLCache | None = None,
              metrics: dict | None = None):
    """装饰器：在被装饰函数外层套 TTL 缓存。

    Args:
        ttl: 缓存有效期（秒）
        key_fn: 自定义 key 拼装（默认 repr(args)+repr(sorted(kwargs))）
        cache: 自定义缓存实例（默认模块单例）
        metrics: 命中/未命中计数 dict

    Example:
        @ttl_cache(ttl=10)
        def get_sector_stats(tab='industry'):
            ...
    """
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        def _default_key(*args, **kwargs) -> str:
            return f"{fn.__module__}.{fn.__qualname__}:{args!r}:{sorted(kwargs.items())!r}"

        def wrapper(*args, **kwargs):
            kf = key_fn or _default_key
            key = kf(*args, **kwargs)
            c = cache if cache is not None else _default
            return c.get_or_load(key, ttl, lambda: fn(*args, **kwargs),
                                 metrics=metrics)[0]
        return wrapper
    return deco
