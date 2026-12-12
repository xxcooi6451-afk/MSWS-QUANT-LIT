"""P1 Task 5：Provider 限流护栏测试。"""
import time
from types import SimpleNamespace

import pytest

from quant.data import provider as provider_mod
from quant.data.provider import TencentProvider, create_provider

_FAKE_BARS = [
    {"date": "2026-09-11", "open": 1.0, "close": 1.1, "high": 1.2,
     "low": 0.9, "volume": 100.0},
]


@pytest.fixture
def fake_bars(monkeypatch):
    monkeypatch.setattr(provider_mod._core, "tencent_klines",
                        lambda code, start, end: list(_FAKE_BARS))


@pytest.fixture
def sleep_spy(monkeypatch):
    calls = []
    # Replace provider_mod.time so unrelated background threads using the
    # global time module cannot contaminate this test-local spy.
    monkeypatch.setattr(
        provider_mod,
        "time",
        SimpleNamespace(monotonic=time.monotonic, sleep=calls.append),
    )
    return calls


class TestThrottleAccounting:
    def test_throttle_sleeps_and_counts(self, fake_bars, sleep_spy):
        p = TencentProvider(min_interval_sec=0.05)
        p.fetch("sh600519", "2026-09-01", "2026-09-12")
        p.fetch("sh600519", "2026-09-01", "2026-09-12")
        assert len(sleep_spy) >= 1
        assert all(0 < s <= 0.05 for s in sleep_spy)
        assert p.throttled_count >= 1

    def test_disabled_by_default(self, fake_bars, sleep_spy):
        p = TencentProvider()
        p.fetch("sh600519", "2026-09-01", "2026-09-12")
        p.fetch("sh600519", "2026-09-01", "2026-09-12")
        assert sleep_spy == []
        assert p.throttled_count == 0

    def test_factory_passthrough(self):
        cached = create_provider("cached", min_interval_sec=0.01)
        assert cached._delegate.min_interval_sec == 0.01
        t = create_provider("tencent", min_interval_sec=0.02)
        assert t.min_interval_sec == 0.02
        csv = create_provider("csv", min_interval_sec=0.0)
        assert csv.min_interval_sec == 0.0
