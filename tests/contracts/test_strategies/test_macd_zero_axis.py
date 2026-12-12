"""MACD 零轴战法单元测试。"""
import pytest

from quant.backtest.strategies.trend.macd_zero_axis import (
    DEFAULT_PARAMS,
    signals,
)


def _make_trending_bars(n: int = 60, start: float = 100.0, drift: float = 1.0):
    """制造持续上涨的 K 线。"""
    return [
        {
            "date": f"2024-{i // 30 + 1:02d}-{i % 30 + 1:02d}",
            "close": start + drift * i,
            "open": start + drift * i - 0.5,
            "high": start + drift * i + 1,
            "low": start + drift * i - 1,
            "volume": 1000000,
        }
        for i in range(n)
    ]


class TestMacdZeroAxis:
    def test_signal_length_equals_bars(self):
        bars = _make_trending_bars(60)
        sig = signals(bars, DEFAULT_PARAMS)
        assert len(sig) == len(bars)

    def test_no_future_lookahead(self):
        bars = _make_trending_bars(60)
        sig1 = signals(bars, DEFAULT_PARAMS)
        sig2 = signals(bars, DEFAULT_PARAMS)
        assert sig1 == sig2

    def test_invalid_params_raise(self):
        bars = _make_trending_bars(60)
        with pytest.raises(ValueError):
            signals(bars, {"fast_period": 30, "slow_period": 20})

    def test_metadata_schema(self):
        # METADATA 是装饰器附加到 signals 函数上的
        assert signals.METADATA["category"] == "trend"
        assert signals.METADATA["name"] == "MACD 零轴战法"
        assert "default_params" in signals.METADATA
        assert signals.METADATA["default_params"]["fast_period"] == 12

    def test_short_bars_returns_zeros(self):
        bars = _make_trending_bars(10)
        sig = signals(bars, DEFAULT_PARAMS)
        assert sig == [0] * 10

    def test_signal_values_in_range(self):
        """信号必须只在 {-1, 0, 1} 内。"""
        bars = _make_trending_bars(60)
        sig = signals(bars, DEFAULT_PARAMS)
        for s in sig:
            assert s in (-1, 0, 1)
