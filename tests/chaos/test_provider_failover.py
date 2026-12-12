"""Plan 2.5 chaos: factor-provider failover, circuit breaking, time boundaries.

Injects provider failures (no network) and checks the registry degrades the way
an operator would expect:

* a failing primary falls through to the next provider by priority;
* a repeatedly-failing provider's breaker opens and it is then skipped;
* when every provider is down the caller gets ``ProviderError``;
* bad time windows and empty results are handled explicitly.
"""

from __future__ import annotations

import threading

import pytest

from quant.data.contract import ProviderError, ProviderNetworkError
from quant.data.factor_registry import FactorRegistry

_RESULT = {"2026-11-10": {"mkt_excess": 0.012, "smb": -0.004}}


class _FakeProvider:
    provider_version = "1.0.0"

    def __init__(self, provider_id: str, *, fail: bool = False, result=None):
        self.provider_id = provider_id
        self.fail = fail
        self.calls = 0
        self._result = _RESULT if result is None else result

    def fetch(self, factors, start, end):  # noqa: D401 - duck-typed provider
        del factors, start, end
        self.calls += 1
        if self.fail:
            raise ProviderNetworkError(
                f"chaos: {self.provider_id} is down", retryable=True
            )
        return self._result


def _registry(*providers, max_retries: int = 0) -> FactorRegistry:
    reg = FactorRegistry(max_retries=max_retries, enable_cache=False)
    for provider in providers:
        reg.register(provider)
    return reg


def test_failing_primary_falls_back_to_secondary():
    flaky = _FakeProvider("primary", fail=True)
    good = _FakeProvider("secondary")
    reg = FactorRegistry(max_retries=0, enable_cache=False)
    reg.register(flaky, priority=10, provider_id="primary")
    reg.register(good, priority=20, provider_id="secondary")

    result = reg.fetch(["mkt_excess"], "2026-11-01", "2026-11-10")

    assert result == _RESULT
    assert flaky.calls >= 1 and good.calls == 1
    assert reg.metrics["fallback"] >= 1
    assert reg.metrics["success"] == 1


def test_all_providers_down_raises_provider_error():
    reg = _registry(_FakeProvider("a", fail=True), _FakeProvider("b", fail=True))
    with pytest.raises(ProviderError):
        reg.fetch(["mkt_excess"], "2026-11-01", "2026-11-10")
    assert reg.metrics["errors"] >= 1


def test_breaker_opens_and_skips_the_dead_provider():
    flaky = _FakeProvider("flaky", fail=True)
    good = _FakeProvider("good")
    reg = FactorRegistry(max_retries=0, enable_cache=False)
    reg.register(flaky, priority=10, provider_id="flaky")
    reg.register(good, priority=20, provider_id="good")

    for _ in range(5):  # failure_threshold default is 5
        assert reg.fetch(["mkt_excess"], "2026-11-01", "2026-11-10") == _RESULT

    entry = reg._entries["flaky"]
    assert entry.breaker.state == "OPEN"

    calls_before = flaky.calls
    assert reg.fetch(["mkt_excess"], "2026-11-01", "2026-11-10") == _RESULT
    assert flaky.calls == calls_before  # skipped by the open breaker
    assert reg.metrics["circuit_open"] >= 1


def test_pinned_provider_that_is_open_raises_retryable_error():
    flaky = _FakeProvider("flaky", fail=True)
    reg = FactorRegistry(max_retries=0, enable_cache=False)
    reg.register(flaky, priority=10, provider_id="flaky")
    for _ in range(5):
        with pytest.raises(ProviderError):
            reg.fetch(["mkt_excess"], "2026-11-01", "2026-11-10")

    assert reg._entries["flaky"].breaker.state == "OPEN"
    with pytest.raises(ProviderNetworkError) as excinfo:
        reg.fetch(["mkt_excess"], "2026-11-01", "2026-11-10", provider="flaky")
    assert excinfo.value.retryable is False


def test_time_boundaries_are_rejected_explicitly():
    reg = _registry(_FakeProvider("good"))
    with pytest.raises(ValueError):
        reg.fetch([], "2026-11-01", "2026-11-10")  # empty factor list
    with pytest.raises(ValueError):
        reg.fetch(["mkt_excess"], "2026-11-10", "2026-11-01")  # start > end


def test_empty_result_from_primary_falls_back():
    empty = _FakeProvider("empty", result={})
    good = _FakeProvider("good")
    reg = FactorRegistry(max_retries=0, enable_cache=False)
    reg.register(empty, priority=10, provider_id="empty")
    reg.register(good, priority=20, provider_id="good")

    result = reg.fetch(["mkt_excess"], "2026-11-01", "2026-11-10")
    assert result == _RESULT
    assert reg.metrics["fallback"] >= 1


def test_registry_survives_concurrent_load_with_flaky_primary():
    """Resource-contention chaos: many threads hitting a flaky primary."""
    flaky = _FakeProvider("primary", fail=True)
    good = _FakeProvider("secondary")
    reg = FactorRegistry(max_retries=0, enable_cache=False)
    reg.register(flaky, priority=10, provider_id="primary")
    reg.register(good, priority=20, provider_id="secondary")

    results: list[dict] = []
    failures: list[Exception] = []

    def worker():
        try:
            results.extend(
                reg.fetch(["mkt_excess"], "2026-11-01", "2026-11-10")
                for _ in range(10)
            )
        except Exception as exc:  # pragma: no cover - failure path
            failures.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not failures
    assert len(results) == 80
    assert all(result == _RESULT for result in results)
    assert reg.metrics["requests"] == 80
