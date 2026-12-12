"""Round 2 contract: DataFeed must route providers through ProviderRegistry.

These tests intentionally avoid network access. They use in-memory providers and
the existing registry state machine.
"""
from __future__ import annotations

import time

from quant.data.provider import (
    DataFeed,
    DataProvider,
    FeedConfig,
    ProviderRequest,
    ProviderResult,
)
from quant.data.providers.circuit_breaker import (
    CircuitBreaker as ProviderPackageCircuitBreaker,
)
from quant.data.providers.registry import (
    ProviderRegistry as ProviderPackageRegistry,
)
from quant.data.registry import CircuitBreaker, ProviderRegistry

_BARS = [{"date": "2026-09-15", "close": 1.0}]


class _StubProvider(DataProvider):
    def __init__(self, provider_id: str, *, bars=None, error=None):
        super().__init__()
        self._id = provider_id
        self._bars = list(bars or [])
        self._error = error
        self.calls = 0

    @property
    def provider_id(self) -> str:
        return self._id

    def fetch(self, code, start, end, *, period="1d"):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return ProviderResult(
            bars=list(self._bars),
            request=ProviderRequest(
                provider_id=self._id,
                provider_version="1.0",
                request_time="",
                response_time="",
                coverage=f"{code} {start}~{end}",
                source=self._id,
                records=len(self._bars),
            ),
        )


def _empty_feed(registry: ProviderRegistry) -> DataFeed:
    return DataFeed(
        config=FeedConfig(
            providers=(),
            max_retries=0,
            enable_holiday_filter=False,
            cache_ttl_sec=0,
        ),
        registry=registry,
    )


def _install(feed: DataFeed, *providers: DataProvider) -> None:
    feed._providers = list(providers)


def test_provider_package_reexports_core_state_machine():
    assert ProviderPackageRegistry is ProviderRegistry
    assert ProviderPackageCircuitBreaker is CircuitBreaker

def test_datafeed_builds_and_registers_providers_through_registry():
    registry = ProviderRegistry()
    feed = DataFeed(
        config=FeedConfig(providers=("stub",), max_retries=0, cache_ttl_sec=0),
        registry=registry,
    )
    stub = _StubProvider("stub", bars=_BARS)
    feed._create_provider = lambda name: stub if name == "stub" else None
    feed._build_providers()

    assert feed.list_providers() == ["stub"]
    assert registry.get_provider("stub") is stub
    assert isinstance(registry.get_breaker("stub"), CircuitBreaker)


def test_datafeed_fetch_uses_registry_providers_and_updates_breakers():
    registry = ProviderRegistry()
    feed = _empty_feed(registry)
    stub = _StubProvider("stub", bars=_BARS)
    _install(feed, stub)

    result = feed.get_klines("sh600519", "2026-09-01", "2026-09-15")

    assert result.ok is True
    assert result.provider == "stub"
    assert registry.get_provider("stub").calls == 1  # type: ignore[attr-defined]
    assert registry.get_breaker("stub").state == "CLOSED"
    assert registry.get_breaker("stub").failure_count == 0


def test_datafeed_failure_updates_only_that_provider_breaker():
    registry = ProviderRegistry()
    feed = _empty_feed(registry)
    failing = _StubProvider("failing", error=RuntimeError("simulated failure"))
    fallback = _StubProvider("fallback", bars=_BARS)
    _install(feed, failing, fallback)

    result = feed.get_klines("sh600519", "2026-09-01", "2026-09-15")

    assert result.ok is True
    assert result.provider == "fallback"
    assert result.fallback_used is True
    assert registry.get_breaker("failing").failure_count == 1
    assert registry.get_breaker("fallback").failure_count == 0


def test_open_circuit_skips_only_its_provider():
    registry = ProviderRegistry()
    feed = _empty_feed(registry)
    blocked = _StubProvider("blocked", bars=_BARS)
    fallback = _StubProvider("fallback", bars=_BARS)
    _install(feed, blocked, fallback)

    feed._ensure_registered(blocked)
    feed._ensure_registered(fallback)
    breaker = registry.get_breaker("blocked")
    breaker.failure_threshold = 1
    breaker.cooldown_sec = 3600.0
    breaker.state = "OPEN"
    breaker.opened_at = time.monotonic()

    result = feed.get_klines("sh600519", "2026-09-01", "2026-09-15")

    assert result.ok is True
    assert result.provider == "fallback"
    assert blocked.calls == 0
    assert fallback.calls == 1
    assert registry.get_breaker("fallback").state == "CLOSED"
