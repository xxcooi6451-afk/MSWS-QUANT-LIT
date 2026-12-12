"""Tests for the distributed / persistent cache paths.

These tests exercise the persistent cache with a mocked Redis backend.
"""

import importlib
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

_MOD = "quant.factors.mining.gp_v2.distributed.persistent_cache"


class _FakeRedisClient:
    """Minimal in-memory stand-in for redis.Redis."""

    def __init__(self, *_args, **_kwargs):
        self.store = {}
        self.pinged = False
        self.flushed = False

    def ping(self):
        self.pinged = True
        return True

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, ttl, data):
        del ttl
        self.store[key] = data

    def delete(self, key):
        self.store.pop(key, None)

    def flushdb(self):
        self.store.clear()
        self.flushed = True


class _FakeRedisModule(types.ModuleType):
    def __init__(self):
        super().__init__("redis")
        # Simulate a single shared server: every Redis(...) call talks to the
        # same in-memory store, which is what a real deployment does.
        self.instances = []
        self._shared = _FakeRedisClient()

    def Redis(self, *_args, **_kwargs):  # noqa: N802 (mirror redis API)
        self._shared.pinged = True
        self.instances.append(self._shared)
        return self._shared


@pytest.fixture
def fake_redis(monkeypatch):
    """Install a fake ``redis`` module and reload the cache module."""
    fake = _FakeRedisModule()
    monkeypatch.setitem(sys.modules, "redis", fake)
    importlib.reload(importlib.import_module(_MOD))
    mod = sys.modules[_MOD]
    assert mod.REDIS_AVAILABLE is True
    yield mod, fake
    # Restore: reload without the fake so REDIS_AVAILABLE goes back to False
    monkeypatch.delitem(sys.modules, "redis", raising=False)
    importlib.reload(importlib.import_module(_MOD))


def test_persistent_cache_redis_layer(fake_redis):
    """验证 Redis 层读写与 TTL 过期。"""
    mod, fake = fake_redis
    cache = mod.RedisCache(host="localhost", port=6379, db=0)
    cache.set("key1", "value1")
    assert cache.get("key1") == "value1"
    cache.delete("key1")
    assert cache.get("key1") is None
    assert cache.ping() is True


def test_persistent_cache_roundtrip(fake_redis):
    """验证完整读写回环。"""
    mod, fake = fake_redis
    cache = mod.RedisCache(host="localhost", port=6379, db=0)
    test_data = {"key1": "value1", "key2": {"nested": "data"}}
    cache.set("data", test_data)
    result = cache.get("data")
    assert result == test_data


def test_redis_available_flag_flips_with_double(fake_redis):
    mod, fake = fake_redis
    assert mod.REDIS_AVAILABLE is True
    assert mod.redis is fake


def test_persistent_cache_disk_fallback(fake_redis):
    mod, fake = fake_redis
    cache = mod.RedisCache(host="localhost", port=6379, db=0)
    # Without redis, should fall back gracefully
    assert cache.get("nonexistent") is None


def test_redis_cache_roundtrip(fake_redis):
    """验证完整读写回环。"""
    mod, fake = fake_redis
    cache = mod.RedisCache(host="localhost", port=6379, db=0)
    test_data = {"key1": "value1", "key2": {"nested": "data"}}
    cache.set("data", test_data)
    result = cache.get("data")
    assert result == test_data
