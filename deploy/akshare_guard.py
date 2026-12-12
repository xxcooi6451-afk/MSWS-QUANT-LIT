"""akshare 调用守卫:限流 + TTL 缓存 + 断路器(进程级)。

动机(2026-09-21 eastmoney 风控实案):push2his 历史K线接口对密集抓取
实施 IP 级静默断连。守卫职责:
  1. 滑动窗口限流:默认 6 次/分钟(VIBE_AK_MAX_PER_MINUTE),超限自动等待,
     最长等待 10s(VIBE_AK_MAX_WAIT);
  2. TTL 内存缓存:K 线类默认 30 分钟(VIBE_AK_CACHE_TTL),命中不消耗配额;
  3. 断路器:连续失败 3 次(VIBE_AK_BREAKER_FAILS)→ 熔断 300s
     (VIBE_AK_BREAKER_COOLDOWN),期间快速失败不再撞墙,冷却后半开试探。

用法(与直接 import akshare 完全一致):
    from deploy.akshare_guard import ak
    ak.stock_zh_a_hist(symbol='600519', _cache_ttl=1800)  # _cache_ttl/_timeout 为守卫参数

线程安全:全部状态在单一锁下读写,与 ThreadingHTTPServer 兼容。
"""
import os
import threading
import time
from collections import deque


def _env_int(name, default):
    try:
        return int(os.environ.get(name) or default)
    except (TypeError, ValueError):
        return default


class CircuitOpen(RuntimeError):
    """断路器开启期间的快速失败异常(不再触网)。"""
    def __init__(self, name):
        super().__init__(f'akshare circuit OPEN, fast-fail: {name}')


class AKGuard:
    """限流 + 缓存 + 断路器三件套。

    now: 单调时钟(注入假时钟便于契约测试)。
    sleep: 等待函数(测试时换成假时钟推进)。
    """

    def __init__(self, max_per_minute=None, cache_ttl=None,
                 breaker_fails=None, breaker_cooldown=None,
                 *, now=None, sleep=None, max_wait=None):
        self._lock = threading.RLock()  # stats() 内会调 state(),需可重入
        self._now = now or time.monotonic
        self._sleep = sleep or time.sleep
        self._max_per_minute = max_per_minute or _env_int('VIBE_AK_MAX_PER_MINUTE', 6)
        self._default_ttl = cache_ttl if cache_ttl is not None \
            else _env_int('VIBE_AK_CACHE_TTL', 1800)
        self._breaker_fails = breaker_fails or _env_int('VIBE_AK_BREAKER_FAILS', 3)
        self._breaker_cooldown = breaker_cooldown or _env_int('VIBE_AK_BREAKER_COOLDOWN', 300)
        self._max_wait = max_wait if max_wait is not None \
            else float(_env_int('VIBE_AK_MAX_WAIT', 10))
        self._window = deque()      # 近 60s 调用时戳(仅未命中缓存的真实调用)
        self._cache = {}            # key -> (expire_at, value)
        self._fails = 0
        self._opened_at = 0.0
        self._calls_total = 0

    # ── 状态与统计 ──────────────────────────────────────────────────────────
    def state(self):
        with self._lock:
            if self._fails >= self._breaker_fails:
                if self._now() - self._opened_at < self._breaker_cooldown:
                    return 'OPEN'
                return 'HALF_OPEN'
            return 'CLOSED'

    def stats(self):
        with self._lock:
            live = sum(1 for v in self._cache.values() if v[0] > self._now())
            return {'calls_total': self._calls_total,
                    'circuit': self.state(),
                    'cache_entries': live,
                    'consecutive_fails': self._fails,
                    'max_per_minute': self._max_per_minute}

    # ── 核心入口 ────────────────────────────────────────────────────────────
    def call(self, func, name=None, *args, _cache_ttl=None, _timeout=None, **kwargs):
        """统一调用入口:name 用于缓存 key 与断路器日志。

        _cache_ttl: 本次调用的缓存有效期(秒);默认取全局 tmpa TTL。
        _timeout:   透传给 AF.timeout(兼容旧 akshare 用法)。
        """
        name = name or getattr(func, '__name__', 'ak_call')
        ttl = self._default_ttl if _cache_ttl is None else _cache_ttl
        if _timeout is not None and func.__name__ == 'get_zh_a_hist':  # 兼容 AF 底层
            kwargs.setdefault('timeout', _timeout)
        key = (name, tuple(sorted(kwargs.items())),
               tuple(a for a in args if isinstance(a, (str, int, float))))
        now = self._now()
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] > now:
                return hit[1]
        self._wait_window()
        self._check_breaker(name, now)
        try:
            result = func(*args, **kwargs)
        except Exception:
            self._record_fail(now)
            raise
        self._record_ok(now, key, ttl, result)
        return result

    # ── 内部:限流 / 断路器 / 记账 ──────────────────────────────────────────
    def _wait_window(self):
        """滑窗限流:满额则睡到最老一条滚出窗口,最长等 _max_wait 秒。"""
        while True:
            with self._lock:
                now = self._now()
                while self._window and now - self._window[0] >= 60:
                    self._window.popleft()
                if len(self._window) < self._max_per_minute:
                    self._window.append(now)
                    return
                wait_s = 60 - (now - self._window[0])
                if wait_s > self._max_wait:  # 等不起:放行但记满(牺牲限流保活)
                    self._window.append(now)
                    return
            self._sleep(min(wait_s, self._max_wait))

    def _check_breaker(self, name, now):
        with self._lock:
            st = 'CLOSED'
            if self._fails >= self._breaker_fails:
                st = 'OPEN' if now - self._opened_at < self._breaker_cooldown else 'HALF_OPEN'
        if st == 'OPEN':
            raise CircuitOpen(name)

    def _record_ok(self, now, key, ttl, result):
        with self._lock:
            self._calls_total += 1
            self._fails = 0  # 任一成功即复位断路器
            if ttl > 0:
                self._cache[key] = (now + ttl, result)

    def _record_fail(self, now):
        with self._lock:
            self._calls_total += 1
            self._fails += 1
            if self._fails >= self._breaker_fails:
                self._opened_at = now


class _AKProxy:
    """akshare 模块代理:函数走守卫,类/属性透传;模块级状态单例。"""

    _guard = None
    _ak_mod = None
    _load_err = None

    @classmethod
    def _bases(cls):
        """惰性解析(守卫, akshare 模块);akshare 未安装也不会在此处炸。"""
        if cls._guard is None:
            cls._guard = AKGuard()
        if cls._ak_mod is None and cls._load_err is None:
            try:
                import importlib
                cls._ak_mod = importlib.import_module('akshare')
            except Exception as e:  # 不可用时延迟暴露错误
                cls._load_err = e
        return cls._guard, cls._ak_mod

    def __getattr__(self, name):
        guard_obj, mod = self._bases()
        if mod is None:
            raise RuntimeError(f'akshare 不可用: {self._load_err}')
        fn = getattr(mod, name)
        if not callable(fn):
            return fn

        def wrapped(*args, **kwargs):
            return guard_obj.call(fn, name, *args, **kwargs)
        return wrapped

    @property
    def guard(self):
        g, _ = self._bases()
        return g


ak = _AKProxy()
