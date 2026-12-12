"""Persistent cache with optional Redis backend."""

from __future__ import annotations

import pickle
import time
from importlib.util import find_spec
from typing import Any

try:
    import redis

    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

FAKEREDIS_AVAILABLE = find_spec("fakeredis") is not None


class RedisCache:
    """Redis-backed cache with local fallback."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        ttl: int = 3600,
    ):
        self.host = host
        self.port = port
        self.db = db
        self.password = password
        self.ttl = ttl
        self._client = None
        self._connected = False
        self._connect()

    def _connect(self) -> None:
        if not REDIS_AVAILABLE:
            return
        try:
            self._client = redis.Redis(
                host=self.host,
                port=self.port,
                db=self.db,
                password=self.password,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            if self._client is not None:
                self._client.ping()
                self._connected = True
        except Exception:
            self._connected = False
            self._client = None

    def get(self, key: str) -> Any | None:
        if not self._connected or not self._client:
            return None
        try:
            data = self._client.get(key)
        except Exception:
            return None
        if not data:
            return None
        try:
            value = pickle.loads(data)
        except Exception:
            return None
        return value

    def set(self, key: str, value: Any, ttl: int | None = None) -> bool:
        if not self._connected or not self._client:
            return False
        try:
            self._client.setex(key, ttl or self.ttl, pickle.dumps(value))
        except Exception:
            return False
        return True

    def delete(self, key: str) -> bool:
        if not self._connected or not self._client:
            return False
        try:
            self._client.delete(key)
        except Exception:
            return False
        return True

    def clear(self) -> bool:
        if not self._connected or not self._client:
            return False
        try:
            self._client.flushdb()
        except Exception:
            return False
        return True

    def ping(self) -> bool:
        if not self._connected or not self._client:
            return False
        try:
            return self._client.ping()
        except Exception:
            return False

    def stats(self) -> dict[str, Any]:
        if not self._connected or not self._client:
            return {"connected": False}
        try:
            info = self._client.info()
            return {
                "connected": True,
                "used_memory": info.get("used_memory_human"),
                "connected_clients": info.get("connected_clients"),
            }
        except Exception:
            return {"connected": False}


class LocalCache:
    """In-memory LRU cache fallback."""

    def __init__(self, max_size: int = 10000, ttl: int = 3600) -> None:
        self.max_size = max_size
        self.ttl = ttl
        self._cache: dict[str, dict[str, Any]] = {}
        self._access_times: dict[str, float] = {}

    def get(self, key: str) -> Any | None:
        if key not in self._cache:
            return None
        entry = self._cache[key]
        if time.time() - entry["time"] > self.ttl:
            del self._cache[key]
            return None
        self._access_times[key] = time.time()
        return entry["value"]

    def set(self, key: str, value: Any) -> None:
        if len(self._cache) >= self.max_size:
            # LRU eviction
            oldest = min(self._access_times, key=self._access_times.get)  # type: ignore[arg-type]
            del self._cache[oldest]
            del self._access_times[oldest]
        self._cache[key] = {"value": value, "time": time.time()}
        self._access_times[key] = time.time()

    def delete(self, key: str) -> bool:
        if key in self._cache:
            del self._cache[key]
            if key in self._access_times:
                del self._access_times[key]
            return True
        return False

    def clear(self) -> None:
        self._cache.clear()
        self._access_times.clear()
