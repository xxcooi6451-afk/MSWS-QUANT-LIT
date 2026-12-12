"""P5 akshare 调用守卫契约：限流 / TTL 缓存 / 断路器。

全部使用合成时钟与假函数，不触网、不依赖 akshare 安装。
"""
import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    'akshare_guard', Path(__file__).resolve().parents[2] / 'deploy' / 'akshare_guard.py')
guard = importlib.util.module_from_spec(_SPEC)
sys.modules['akshare_guard'] = guard
_SPEC.loader.exec_module(guard)


class FakeClock:
    def __init__(self):
        self.t = 1000.0
    def __call__(self):
        return self.t
    def sleep(self, s):  # 假睡眠:直接推进时钟
        self.t += s


def _mk_guard(clock, max_per_minute=3):
    return guard.AKGuard(max_per_minute=max_per_minute, now=clock, sleep=clock.sleep)


def test_rate_limit_series_within_minute():
    clock = FakeClock()
    g = _mk_guard(clock, max_per_minute=3)
    calls = {'n': 0}
    def f():
        calls['n'] += 1
        return calls['n']
    assert g.call(f, 'echo') == 1
    assert g.call(f, 'echo2') == 2
    assert g.call(f, 'echo3') == 3
    # 第 4 次(同分钟内)应触发等待——假睡眠直接推进时钟,不真等
    assert g.call(f, 'echo4') == 4
    assert calls['n'] == 4
    # 窗口推进后应能再调
    clock.t += 61.0
    assert g.call(f, 'echo5') == 5


def test_cache_hit_skips_rate_limit_and_calls():
    clock = FakeClock()
    g = _mk_guard(clock, max_per_minute=1)  # 极严限流
    runs = {'n': 0}
    def f(x):
        runs['n'] += 1
        return x * 2
    assert g.call(f, 'mul', x=2, _cache_ttl=300) == 4
    # 缓存命中:同参数再来 5 次,不增加调用、也不受限流影响
    for _ in range(5):
        assert g.call(f, 'mul', x=2, _cache_ttl=300) == 4
    assert runs['n'] == 1


def test_cache_expires_after_ttl():
    clock = FakeClock()
    g = _mk_guard(clock)
    runs = {'n': 0}
    def f(x):
        runs['n'] += 1
        return x * 2
    g.call(f, 'mul', x=2, _cache_ttl=60)
    clock.t += 61.0  # 过 TTL
    g.call(f, 'mul', x=2, _cache_ttl=60)
    assert runs['n'] == 2


def test_cache_key_distinguishes_args():
    clock = FakeClock()
    g = _mk_guard(clock)
    assert g.call(lambda x: x, 'id', x=1, _cache_ttl=300) == 1
    assert g.call(lambda x: x, 'id', x=2, _cache_ttl=300) == 2  # 不同参数不命中


def test_circuit_breaker_opens_after_failures():
    clock = FakeClock()
    g = _mk_guard(clock)
    def boom():
        raise RuntimeError('net down')
    for _ in range(3):
        with pytest.raises(RuntimeError):
            g.call(boom, 'boom')
    # 熔断:再调不执行原函数,直接 CircuitOpen
    assert g.state() == 'OPEN'
    called = {'n': 0}
    def spy():
        called['n'] += 1
        return 'ok'
    with pytest.raises(guard.CircuitOpen):
        g.call(spy, 'bye')
    assert called['n'] == 0  # 未真正执行


def test_circuit_breaker_half_open_recovers():
    clock = FakeClock()
    g = _mk_guard(clock, max_per_minute=100)
    def boom():
        raise RuntimeError('x')
    for _ in range(3):
        with pytest.raises(RuntimeError):
            g.call(boom, 'b')
    assert g.state() == 'OPEN'
    clock.t += 301  # 过冷却窗口
    def ok():
        return 'back'
    ok.__name__ = 'ok'
    assert g.call(ok, 'ok') == 'back'  # half-open 试探成功
    assert g.state() == 'CLOSED'


def test_failure_not_cached():
    clock = FakeClock()
    g = _mk_guard(clock, max_per_minute=100)
    n = {'v': 0}
    def flaky():
        n['v'] += 1
        if n['v'] == 1:
            raise RuntimeError('first fail')
        return 'ok'
    with pytest.raises(RuntimeError):
        g.call(flaky, 'flaky', _cache_ttl=300)
    assert g.call(flaky, 'flaky', _cache_ttl=300) == 'ok'  # 失败不进缓存


def test_stats_exposed():
    clock = FakeClock()
    g = _mk_guard(clock)
    g.call(lambda: 1, 'a')
    s = g.stats()
    assert s['calls_total'] == 1 and s['circuit'] == 'CLOSED'
    assert s['cache_entries'] == 1
