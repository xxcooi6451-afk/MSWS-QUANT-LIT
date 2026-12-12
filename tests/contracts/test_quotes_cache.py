"""P1-1 契约测试：app_server 的 tencent_quotes 进程内 TTL 缓存。

锁定行为：
- TTL 内相同 codes 集合二次请求命中缓存，不重复触网
- 键 = tuple(sorted(codes))，乱序请求共享缓存
- 空结果不缓存；命中返回拷贝，调用方修改不污染缓存
- TTL<=0 完全关闭直连；quotes.cache.hit/miss 指标递增
"""
import importlib.util
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_quotes_cache", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeQuotes:
    def __init__(self):
        self.calls = 0

    def __call__(self, codes):
        self.calls += 1
        return {c: {'name': f'n{c}', 'price': 10.0, 'pct': 1.0} for c in codes}


@pytest.fixture
def env(monkeypatch):
    app = _load_app_server()
    fake = _FakeQuotes()
    monkeypatch.setattr(app.core, 'tencent_quotes', fake)
    monkeypatch.setattr(app, '_QUOTES_CACHE', {}, raising=False)
    monkeypatch.setattr(app, '_QUOTES_CACHE_TTL', 3, raising=False)
    return app, fake


def test_second_call_within_ttl_served_from_cache(env):
    app, fake = env
    r1 = app._cached_tencent_quotes(['sh600519'])
    r2 = app._cached_tencent_quotes(['sh600519'])
    assert fake.calls == 1, 'TTL 内二次请求应由缓存服务'
    assert r1 == r2


def test_ttl_expiry_refetches(env):
    app, fake = env
    app._cached_tencent_quotes(['sh600519'])
    key = ('sh600519',)
    ts, val = app._QUOTES_CACHE[key]
    app._QUOTES_CACHE[key] = (time.monotonic() - app._QUOTES_CACHE_TTL - 1, val)
    app._cached_tencent_quotes(['sh600519'])
    assert fake.calls == 2, 'TTL 过期后应重新触网'


def test_different_codes_not_shared(env):
    app, fake = env
    app._cached_tencent_quotes(['sh600519'])
    app._cached_tencent_quotes(['sz000001'])
    assert fake.calls == 2, '不同代码集合不应共享缓存'


def test_cache_key_order_insensitive(env):
    app, fake = env
    app._cached_tencent_quotes(['sz000001', 'sh600519'])
    app._cached_tencent_quotes(['sh600519', 'sz000001'])
    assert fake.calls == 1, '乱序的相同代码集合应共享缓存'


def test_empty_result_not_cached(env, monkeypatch):
    app, fake = env
    monkeypatch.setattr(app.core, 'tencent_quotes', lambda codes: {})
    app._cached_tencent_quotes(['sh600519'])
    assert ('sh600519',) not in app._QUOTES_CACHE, '空结果不应写入缓存'
    monkeypatch.setattr(app.core, 'tencent_quotes', fake)
    app._cached_tencent_quotes(['sh600519'])
    assert fake.calls == 1, '空结果未缓存时，下一次请求应真实触网'


def test_cache_returns_copy(env):
    app, fake = env
    r1 = app._cached_tencent_quotes(['sh600519'])
    r1['sh600519']['price'] = 999.0
    r1['sh600519']['injected'] = True
    r2 = app._cached_tencent_quotes(['sh600519'])
    assert fake.calls == 1
    assert r2['sh600519']['price'] == 10.0, '命中应返回拷贝，不受调用方污染'
    assert 'injected' not in r2['sh600519']


def test_cache_disabled_with_zero_ttl(env, monkeypatch):
    app, fake = env
    monkeypatch.setattr(app, '_QUOTES_CACHE_TTL', 0)
    app._cached_tencent_quotes(['sh600519'])
    app._cached_tencent_quotes(['sh600519'])
    assert fake.calls == 2, 'TTL=0 时应每次直连'
    assert app._QUOTES_CACHE == {}, 'TTL=0 时不应写缓存'


def test_hit_miss_metrics(env):
    app, _ = env
    counters = app._METRICS.snapshot()['counters']
    h0 = counters.get('quotes.cache.hit', 0)
    m0 = counters.get('quotes.cache.miss', 0)
    app._cached_tencent_quotes(['sh600519'])
    app._cached_tencent_quotes(['sh600519'])
    counters = app._METRICS.snapshot()['counters']
    assert counters.get('quotes.cache.hit', 0) == h0 + 1, '命中应累计 quotes.cache.hit'
    assert counters.get('quotes.cache.miss', 0) >= m0 + 1, '未命中应累计 quotes.cache.miss'
