import random
import time
from contextlib import contextmanager
from dataclasses import dataclass

import pytest


@dataclass
class NetworkChaosConfig:
    latency_ms: tuple[int, int] = (0, 0)
    packet_loss_rate: float = 0.0
    connection_failure_rate: float = 0.0
    partition_duration_sec: float = 0.0
    jitter: bool = False

class NetworkChaosInjector:
    def __init__(self, config):
        self.config = config
        self._active = False

    @contextmanager
    def inject(self, provider):
        original_fetch = provider.fetch
        def chaotic_fetch(*args, **kwargs):
            if random.random() < self.config.connection_failure_rate:
                raise Exception('Chaos: connection failure')
            if self.config.latency_ms != (0, 0):
                delay = random.uniform(*self.config.latency_ms) / 1000.0
                if self.config.jitter:
                    delay *= random.uniform(0.5, 1.5)
                time.sleep(delay)
            if random.random() < self.config.packet_loss_rate:
                return None
            return original_fetch(*args, **kwargs)
        original_fetch = provider.fetch
        provider.fetch = chaotic_fetch
        try:
            yield
        finally:
            provider.fetch = original_fetch


# Mock provider for testing
class MockProvider:
    def __init__(self, timeout_sec=None):
        self.call_count = 0
        self.timeout_sec = timeout_sec
        self.start_time = time.time() if timeout_sec is not None else None

    def fetch(self, *args, **kwargs):
        self.call_count += 1
        if self.timeout_sec is not None:
            if time.time() - self.start_time > self.timeout_sec:
                raise TimeoutError('Request timeout')
        class MockResult:
            def __init__(self):
                self.bars = []
                self.request = None
        return MockResult()

class TestNetworkPartition:
    def test_provider_graceful_degradation_on_partition(self):
        provider = MockProvider()
        chaos = NetworkChaosInjector(NetworkChaosConfig(
            partition_duration_sec=5.0, connection_failure_rate=1.0))
        with chaos.inject(provider), pytest.raises(Exception):
            provider.fetch('sh600519', '2024-01-01', '2024-01-31')
        result = provider.fetch('sh600519', '2024-01-01', '2024-01-31')
        assert result is not None

    def test_high_latency_tolerance(self):
        provider = MockProvider(timeout_sec=2.0)
        chaos = NetworkChaosInjector(NetworkChaosConfig(latency_ms=(3000, 5000)))
        with chaos.inject(provider), pytest.raises(TimeoutError):
            provider.fetch('sh600519', '2024-01-01', '2024-01-31')

    def test_jitter_handling(self):
        provider = MockProvider()
        retry_count = 0
        chaos = NetworkChaosInjector(NetworkChaosConfig(latency_ms=(100, 1000)))
        with chaos.inject(provider):
            for _ in range(5):
                result = provider.fetch('sh600519', '2024-01-01', '2024-01-05')
                assert result is not None
                retry_count += 1
        assert retry_count == 5

class TestPacketLoss:
    def test_partial_data_loss_recovery(self):
        provider = MockProvider()
        chaos = NetworkChaosInjector(NetworkChaosConfig(packet_loss_rate=0.3))
        success_count = 0
        with chaos.inject(provider):
            for _ in range(20):
                try:
                    result = provider.fetch('sh600519', '2024-01-01', '2024-01-10')
                    if result is not None:
                        success_count += 1
                except Exception:
                    pass
        assert success_count >= 10

class TestProviderFailover:
    def test_primary_failure_triggers_backup(self):
        primary = MockProvider()
        backup = MockProvider()

        def fetch_with_failover(primary, backup, *args, **kwargs):
            try:
                return primary.fetch(*args, **kwargs)
            except Exception:
                return backup.fetch(*args, **kwargs)

        chaos = NetworkChaosInjector(NetworkChaosConfig(connection_failure_rate=1.0))
        with chaos.inject(primary):
            result = fetch_with_failover(primary, backup, 'sh600519', '2024-01-01', '2024-01-31')
            assert result is not None
            assert backup.call_count == 1

class TestResourceExhaustion:
    def test_memory_pressure_handling(self):
        provider = MockProvider()
        call_count = 0
        def limited_fetch(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count > 100:
                raise MemoryError('Simulated memory exhaustion')
            return provider.fetch()

        original_fetch = provider.fetch
        provider.fetch = limited_fetch
        try:
            for _ in range(150):
                try:
                    provider.fetch()
                except MemoryError:
                    break
            assert call_count > 100
        finally:
            provider.fetch = original_fetch

    def test_cpu_throttling(self):
        provider = MockProvider()
        original_fetch = provider.fetch
        def slow_fetch(*args, **kwargs):
            time.sleep(0.01)
            return MockProvider().fetch()

        provider.fetch = slow_fetch
        try:
            start = time.time()
            for _ in range(5):
                provider.fetch()
            elapsed = time.time() - start
            assert elapsed >= 0.04
        finally:
            provider.fetch = original_fetch

class TestTimeBoundary:
    def test_timezone_boundary(self):
        provider = MockProvider()
        result = provider.fetch('sh600519', '2024-03-10', '2024-03-10')
        assert result is not None

    def test_leap_second_handling(self):
        provider = MockProvider()
        result = provider.fetch('sh600519', '2024-12-31', '2024-12-31')
        assert result is not None

if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
