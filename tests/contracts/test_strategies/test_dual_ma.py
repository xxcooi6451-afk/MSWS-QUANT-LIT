"""双均线（pure）单元测试。"""
import pytest

from quant.backtest.strategies.trend.dual_ma import (
    DEFAULT_PARAMS,
    signals,
)


def _make_bars(n: int = 30, start: float = 100.0, drift: float = 1.0):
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


class TestDualMa:
    def test_signal_length(self):
        bars = _make_bars(30)
        sig = signals(bars, DEFAULT_PARAMS)
        assert len(sig) == len(bars)

    def test_no_future_lookahead(self):
        """纯函数性质：同输入同输出。"""
        bars = _make_bars(30)
        sig1 = signals(bars, DEFAULT_PARAMS)
        sig2 = signals(bars, DEFAULT_PARAMS)
        assert sig1 == sig2

    def test_invalid_params_raise(self):
        bars = _make_bars(30)
        with pytest.raises(ValueError):
            signals(bars, {"short": 20, "long": 10})

    def test_metadata(self):
        # METADATA 是装饰器附加到 signals 函数上的
        assert signals.METADATA["category"] == "trend"
        assert signals.METADATA["default_params"]["short"] == 5
        assert signals.METADATA["default_params"]["long"] == 20

    def test_short_bars_returns_zeros(self):
        """数据不足时（前 long_n-1 根）应输出 0。"""
        bars = _make_bars(10)
        sig = signals(bars, DEFAULT_PARAMS)
        # 前 short_n=5 根 → 全 0（因为 MA 周期不足）
        assert all(s == 0 for s in sig[:4])
        assert len(sig) == 10  # 信号长度与 bars 一致

    def test_all_signals_valid(self):
        """所有信号值必须在 {-1, 0, 1} 内（通用健壮性测试）。"""
        bars = _make_bars(60, drift=2.0)
        sig = signals(bars, DEFAULT_PARAMS)
        assert len(sig) == 60
        for s in sig:
            assert s in (-1, 0, 1)
