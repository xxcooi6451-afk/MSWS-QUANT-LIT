"""provider 基类的测试（此前 52.4% 覆盖）。

覆盖 _run_with_timeout 的三条路径（正常/异常/超时）与 _throttle 的限速语义，
以及基类的默认实现。
"""
from __future__ import annotations

import threading

import pytest

from quant.data.providers.base import DataProvider, _run_with_timeout


class _Provider(DataProvider):
    @property
    def provider_id(self):
        return "stub"

    def fetch(self, code, start, end, *, period="1d"):
        raise NotImplementedError


class _FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        self.slept += seconds
        self.t += seconds


@pytest.fixture()
def clock(monkeypatch):
    from quant.data import provider as facade

    fake = _FakeClock()
    monkeypatch.setattr(facade, "time", fake)
    return fake


class TestRunWithTimeout:
    def test_returns_value(self):
        assert _run_with_timeout(lambda: 42, 1.0, "t") == 42

    def test_passes_args_and_kwargs(self):
        assert _run_with_timeout(lambda a, b=0: a + b, 1.0, "t", 1, b=2) == 3

    def test_propagates_exception(self):
        def boom():
            raise ValueError("upstream")

        with pytest.raises(ValueError, match="upstream"):
            _run_with_timeout(boom, 1.0, "t")

    def test_raises_timeout_with_provider_name(self):
        gate = threading.Event()
        try:
            with pytest.raises(TimeoutError) as excinfo:
                _run_with_timeout(gate.wait, 0.05, "slow-provider")
            assert "slow-provider" in str(excinfo.value)
        finally:
            gate.set()          # 放掉 worker，避免它一直挂着

    def test_none_return_is_preserved(self):
        assert _run_with_timeout(lambda: None, 1.0, "t") is None


class TestThrottle:
    def test_disabled_when_interval_zero(self, clock):
        provider = _Provider(min_interval_sec=0.0)
        provider._throttle()
        provider._throttle()
        assert clock.slept == 0.0
        assert provider.throttled_count == 0

    def test_first_call_does_not_sleep(self, clock):
        provider = _Provider(min_interval_sec=1.0)
        provider._throttle()
        assert clock.slept == 0.0
        assert provider._last_request_at == 1000.0

    def test_second_call_too_soon_sleeps_the_remainder(self, clock):
        provider = _Provider(min_interval_sec=1.0)
        provider._throttle()
        clock.t += 0.3
        provider._throttle()
        assert clock.slept == pytest.approx(0.7)
        assert provider.throttled_count == 1
        assert provider._last_request_at == pytest.approx(1001.0)

    def test_second_call_after_enough_time_does_not_sleep(self, clock):
        provider = _Provider(min_interval_sec=1.0)
        provider._throttle()
        clock.t += 5.0
        provider._throttle()
        assert clock.slept == 0.0
        assert provider.throttled_count == 0


class TestDataframeRecords:
    def test_none_and_empty_return_empty_list(self):
        import pandas as pd

        from quant.data.providers.base import _dataframe_records

        assert _dataframe_records(None) == []
        assert _dataframe_records(pd.DataFrame()) == []

    def test_records_are_extracted(self):
        import pandas as pd

        from quant.data.providers.base import _dataframe_records

        frame = pd.DataFrame({"a": [1, 2]})
        assert _dataframe_records(frame) == [{"a": 1}, {"a": 2}]


class TestDefaults:
    def test_provider_version_default(self):
        assert _Provider().provider_version == "1.0.0"

    def test_is_available_defaults_true(self):
        assert _Provider().is_available() is True

    def test_close_is_a_noop(self):
        _Provider().close()          # 不应抛错

    def test_adjust_defaults_to_qfq(self):
        assert _Provider.adjust == "qfq"
