"""In-memory provider cache and compatibility provider factory."""

from __future__ import annotations

import time
from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from typing import Literal

from ..bars import validate_granularity
from .base import DataProvider, ProviderRequest, ProviderResult, _now_iso
from .csv import CsvProvider
from .tencent import TencentProvider

# ── Cached Provider（带缓存）─────────────────────────────────────────────────

@dataclass
class _CacheEntry:
    bars: list
    request: ProviderRequest
    cached_at: float = 0.0


class CachedProvider(DataProvider):
    """带内存缓存的 Provider（断网可跑）。"""

    def __init__(self, delegate: DataProvider, ttl_seconds: int = 86400):
        super().__init__(min_interval_sec=getattr(delegate, "min_interval_sec", 0.0))
        self._delegate = delegate
        self._ttl = ttl_seconds
        self._cache: dict[str, _CacheEntry] = {}

    @property
    def provider_id(self) -> str:
        return f"cached_{self._delegate.provider_id}"

    @property
    def provider_version(self) -> str:
        return self._delegate.provider_version

    def fetch(self, code: str, start: str, end: str, *,
              period: str = "1d") -> ProviderResult:
        key = f"{code}:{start}:{end}:{validate_granularity(period)}"
        entry = self._cache.get(key)
        if entry and (time.monotonic() - entry.cached_at) < self._ttl:
            cached_req = _dc_replace(entry.request,
                                     request_time=_now_iso(),
                                     response_time=_now_iso())
            return ProviderResult(bars=entry.bars, request=cached_req)
        result = self._delegate.fetch(code, start, end, period=period)
        self._cache[key] = _CacheEntry(bars=result.bars, request=result.request,
                                       cached_at=time.monotonic())
        return result

    def clear_cache(self):
        self._cache.clear()


# ── Provider 工厂 ─────────────────────────────────────────────────────────────

def create_provider(provider_type: Literal["tencent", "csv", "cached"] = "tencent",
                   snapshot_root: str | None = None,
                   cache_ttl: int = 86400,
                   min_interval_sec: float = 0.0) -> DataProvider:
    """Provider 工厂。"""
    if provider_type == "tencent":
        return TencentProvider(min_interval_sec=min_interval_sec)
    if provider_type == "csv":
        return CsvProvider(snapshot_root=snapshot_root,
                           min_interval_sec=min_interval_sec)
    if provider_type == "cached":
        return CachedProvider(TencentProvider(min_interval_sec=min_interval_sec),
                              ttl_seconds=cache_ttl)
    raise ValueError(f"不支持的 provider_type: {provider_type!r}")


# ════════════════════════════════════════════════════════════════════════════
