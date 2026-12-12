"""Offline contracts for ProviderRegistry dispatch and compatibility paths."""
from __future__ import annotations

import time
from typing import Any

import pytest

import quant.data.registry as registry_module
from quant.data.contract import (
    KLine,
    ProviderDataError,
    ProviderError,
    ProviderNetworkError,
    ProviderResponse,
)
from quant.data.registry import CircuitBreaker, ProviderRegistry
from tests.fixtures.provider_fixtures import make_klines

_BARS = make_klines("sh600519", "2024-01-02", n=2)
_START = "2024-01-02"
_END = "2024-01-05"


class _ResponseProvider:
    def __init__(
        self,
        provider_id: str,
        *,
        bars: list[KLine] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.provider_version = "1.0.0"
        self.bars = list(bars or [])
        self.error = error
        self.calls = 0

    def fetch(
        self, symbol: str, start: str, end: str, *, adjust: str = "qfq"
    ) -> ProviderResponse:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return ProviderResponse(
            symbol=symbol,
            bars=tuple(self.bars),
            provider_id=self.provider_id,
            provider_version=self.provider_version,
        )


class _LegacyProvider:
    def __init__(self, provider_id: str, raw: Any) -> None:
        self.provider_id = provider_id
        self.provider_version = "0.9.0"
        self.raw = raw
        self.calls = 0

    def fetch(
        self, symbol: str, start: str, end: str, *, adjust: str = "qfq"
    ) -> Any:
        self.calls += 1
        return self.raw


def test_direct_provider_fetch_does_not_consider_lower_priority_fallbacks():
    registry = ProviderRegistry(max_retries=0)
    primary = _ResponseProvider("primary", bars=_BARS)
    secondary = _ResponseProvider("secondary", bars=_BARS)
    registry.register(primary, priority=10)
    registry.register(secondary, priority=20)

    response = registry.fetch("sh600519", _START, _END, provider="secondary")

    assert response.provider_id == "secondary"
    assert primary.calls == 0
    assert secondary.calls == 1
    assert registry.metrics["success"] == 1
    assert registry.metrics["fallback"] == 0


def test_direct_provider_fetch_rejects_missing_and_open_providers():
    registry = ProviderRegistry(max_retries=0)
    provider = _ResponseProvider("direct", bars=_BARS)
    registry.register(provider)

    with pytest.raises(ProviderNetworkError, match="熔断中"):
        entry = registry.get_breaker("direct")
        entry.state = "OPEN"
        entry.opened_at = time.monotonic()
        registry.fetch("sh600519", _START, _END, provider="direct")

    with pytest.raises(ProviderNetworkError, match="熔断中"):
        registry.fetch("sh600519", _START, _END, provider="direct")
    with pytest.raises(ProviderError, match="不存在"):
        registry.fetch("sh600519", _START, _END, provider="missing")

    assert provider.calls == 0
    assert registry.metrics["circuit_open"] == 2


def test_circuit_breaker_half_open_success_and_failure_close_the_loop():
    breaker = CircuitBreaker(failure_threshold=1, cooldown_sec=0.0)
    breaker.record_failure()
    assert breaker.state == "OPEN"

    assert breaker.can_try() is True
    assert breaker.state == "HALF_OPEN"
    breaker.on_half_open_result(True)
    assert breaker.state == "CLOSED"
    assert breaker.failure_count == 0

    breaker.record_failure()
    assert breaker.can_try() is True
    breaker.on_half_open_result(False)
    assert breaker.state == "OPEN"
    assert breaker.opened_at > 0.0


def test_registry_wraps_legacy_dict_and_list_responses():
    registry = ProviderRegistry(max_retries=0)
    raw_bars = [bar.to_dict() for bar in _BARS]
    dict_provider = _LegacyProvider("legacy-dict", {"bars": raw_bars})
    list_provider = _LegacyProvider("legacy-list", raw_bars)
    registry.register(dict_provider)
    registry.register(list_provider)

    dict_response = registry.fetch("sh600519", _START, _END, provider="legacy-dict")
    list_response = registry.fetch("sh600519", _START, _END, provider="legacy-list")

    assert dict_response.provider_id == "legacy-dict"
    assert list_response.provider_id == "legacy-list"
    assert len(dict_response.bars) == len(_BARS)
    assert len(list_response.bars) == len(_BARS)
    assert dict_provider.calls == 1
    assert list_provider.calls == 1


def test_fetch_all_isolates_provider_failures():
    registry = ProviderRegistry(max_retries=0)
    success = _ResponseProvider("success", bars=_BARS)
    failure = _ResponseProvider(
        "failure", error=ProviderDataError("invalid payload")
    )
    registry.register(success, priority=10)
    registry.register(failure, priority=20)

    results = registry.fetch_all("sh600519", _START, _END)

    assert set(results) == {"success"}
    assert results["success"].provider_id == "success"
    assert failure.calls == 1


def test_registry_lifecycle_methods_control_dispatch_state():
    registry = ProviderRegistry(max_retries=0)
    provider = _ResponseProvider("managed", bars=_BARS)
    registry.register(provider, priority=7)

    assert registry.has_provider("managed") is True
    assert registry.get_provider("managed") is provider
    assert registry.list_providers() == [
        {
            "id": "managed",
            "priority": 7,
            "enabled": True,
            "state": "CLOSED",
            "failure_count": 0,
        }
    ]

    registry.disable("managed")
    with pytest.raises(Exception, match="无可用 provider"):
        registry.fetch("sh600519", _START, _END)

    registry.enable("managed")
    assert registry.fetch("sh600519", _START, _END).provider_id == "managed"

    registry.unregister("managed")
    assert registry.has_provider("managed") is False
    with pytest.raises(Exception, match="不存在"):
        registry.get_breaker("managed")


def test_registry_rejects_invalid_configuration_and_missing_provider_ids():
    with pytest.raises(ValueError, match="health_check_interval_sec"):
        ProviderRegistry(health_check_interval_sec=-1)

    registry = ProviderRegistry()
    with pytest.raises(ValueError, match="provider_id"):
        registry.register(object())

    provider = _ResponseProvider("duplicate", bars=_BARS)
    registry.register(provider)
    registry.register(provider)
    assert registry.has_provider("duplicate") is True


def test_direct_provider_failure_updates_metrics_and_breaker():
    registry = ProviderRegistry(max_retries=0)
    provider = _ResponseProvider(
        "direct", error=ProviderNetworkError("temporary outage", retryable=True)
    )
    registry.register(provider)

    with pytest.raises(ProviderNetworkError, match="temporary outage"):
        registry.fetch("sh600519", _START, _END, provider="direct")

    assert registry.metrics["errors"] == 1
    assert registry.get_breaker("direct").failure_count == 1


def test_registry_does_not_retry_deterministic_parse_errors():
    registry = ProviderRegistry(max_retries=3)
    provider = _ResponseProvider("parse", error=ValueError("bad payload"))
    registry.register(provider)

    with pytest.raises(ProviderDataError, match="bad payload"):
        registry.fetch("sh600519", _START, _END, provider="parse")

    assert provider.calls == 1


def test_registry_retries_unknown_errors_until_limit(monkeypatch):
    monkeypatch.setattr(registry_module.time, "sleep", lambda _seconds: None)
    registry = ProviderRegistry(max_retries=1)
    provider = _ResponseProvider("unknown", error=RuntimeError("boom"))
    registry.register(provider)

    with pytest.raises(ProviderDataError, match="RuntimeError"):
        registry.fetch("sh600519", _START, _END, provider="unknown")

    assert provider.calls == 2
    assert registry.metrics["retry"] == 1


def test_registry_retries_partial_responses(monkeypatch):
    monkeypatch.setattr(registry_module.time, "sleep", lambda _seconds: None)

    class PartialProvider:
        provider_id = "partial"
        provider_version = "1.0.0"

        def __init__(self) -> None:
            self.calls = 0

        def fetch(
            self, symbol: str, start: str, end: str, *, adjust: str = "qfq"
        ) -> ProviderResponse:
            self.calls += 1
            bars = (_BARS[0],) if self.calls == 1 else tuple(_BARS)
            return ProviderResponse(
                symbol=symbol,
                bars=bars,
                provider_id=self.provider_id,
                provider_version=self.provider_version,
                is_partial=self.calls == 1,
                missing_dates=("2024-01-03",) if self.calls == 1 else (),
            )

    registry = ProviderRegistry(max_retries=1)
    provider = PartialProvider()
    registry.register(provider)

    response = registry.fetch("sh600519", _START, _END, provider="partial")

    assert provider.calls == 2
    assert response.is_partial is False
    assert registry.metrics["retry"] == 1


def test_registry_validation_rejects_empty_and_unknown_payloads():
    registry = ProviderRegistry(max_retries=0)
    empty = _ResponseProvider("empty", bars=[])
    registry.register(empty)
    with pytest.raises(ProviderDataError, match="响应无数据"):
        registry.fetch("sh600519", _START, _END, provider="empty")

    unknown = _LegacyProvider("unknown", object())
    registry.register(unknown)
    with pytest.raises(ProviderDataError, match="无法识别"):
        registry.fetch("sh600519", _START, _END, provider="unknown")

    _ResponseProvider("reversed", bars=list(reversed(_BARS)))
    invalid_bar = KLine(
        date="2024-01-02",
        symbol="sh600519",
        open=200.0,
        high=100.0,
        low=1.0,
        close=50.0,
        volume=1.0,
        amount=1.0,
    )
    soft_invalid = _ResponseProvider("soft-invalid", bars=[invalid_bar])
    registry.register(soft_invalid)
    response = registry.fetch("sh600519", _START, _END, provider="soft-invalid")
    assert len(response.bars) == 1
