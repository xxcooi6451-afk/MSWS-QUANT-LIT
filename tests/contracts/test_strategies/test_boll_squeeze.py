"""布林带收口策略单元测试。"""
import math

from quant.backtest.strategies.mean_reversion.boll_squeeze import (
    DEFAULT_PARAMS,
    METADATA,
    signals,
)


def _make_squeeze_then_breakout_bars(n: int = 120):
    """前 80 天横盘（收口），后 40 天大涨突破上轨。"""
    bars = []
    for i in range(n):
        if i < 80:
            close = 100 + math.sin(i / 10) * 1   # 横盘
        else:
            close = 100 + (i - 80) * 0.8         # 突破上涨
        bars.append({
            "date": f"2024-{i // 30 + 1:02d}-{i % 30 + 1:02d}",
            "close": close,
            "open": close - 0.3,
            "high": close + 0.5,
            "low": close - 0.5,
            "volume": 1000000,
        })
    return bars


class TestBollSqueeze:
    def test_signal_length(self):
        bars = _make_squeeze_then_breakout_bars(120)
        sig = signals(bars, DEFAULT_PARAMS)
        assert len(sig) == 120

    def test_metadata(self):
        assert METADATA["category"] == "mean_reversion"
        assert METADATA["default_params"]["period"] == 20

    def test_short_data_returns_zeros(self):
        bars = _make_squeeze_then_breakout_bars(30)
        sig = signals(bars, DEFAULT_PARAMS)
        assert sig == [0] * 30

    def test_signal_values_in_range(self):
        bars = _make_squeeze_then_breakout_bars(120)
        sig = signals(bars, DEFAULT_PARAMS)
        for s in sig:
            assert s in (-1, 0, 1)

    def test_custom_params(self):
        params = {"period": 15, "k": 1.5, "squeeze_lookback": 40}
        bars = _make_squeeze_then_breakout_bars(120)
        sig = signals(bars, params)
        assert len(sig) == 120
