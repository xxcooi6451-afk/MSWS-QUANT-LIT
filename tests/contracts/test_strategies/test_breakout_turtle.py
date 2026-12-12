"""突破 + 海龟策略单元测试。"""

from quant.backtest.strategies.trend.breakout import (
    DEFAULT_PARAMS as BREAKOUT_PARAMS,
)
from quant.backtest.strategies.trend.breakout import (
    signals as breakout_signals,
)
from quant.backtest.strategies.trend.turtle import (
    DEFAULT_PARAMS as TURTLE_PARAMS,
)
from quant.backtest.strategies.trend.turtle import (
    signals as turtle_signals,
)


def _make_breakout_bars(n: int = 30):
    """前 20 天横盘，第 21 天突破，第 26 天起跌破止损。"""
    bars = []
    for i in range(n):
        if i < 20:
            close = 100 + (i % 3) * 0.1      # 横盘
        elif i == 20:
            close = 110                      # 大涨突破
        elif i < 25:
            close = 112 - (i - 20) * 0.3     # 小幅回落
        else:
            close = 100 - (i - 25) * 2       # 跌破止损
        bars.append({
            "date": f"2024-01-{i + 1:02d}",
            "close": close,
            "open": close - 0.5,
            "high": close + 0.5,
            "low": close - 1,
            "volume": 1000000 + i * 200000,  # 突破时放量（i=20 时 ratio=2.2x > 1.5）
        })
    return bars


class TestBreakout:
    def test_signal_length(self):
        bars = _make_breakout_bars(30)
        sig = breakout_signals(bars, BREAKOUT_PARAMS)
        assert len(sig) == 30

    def test_breakout_detected(self):
        """突破日（i=20）应有买入信号。"""
        bars = _make_breakout_bars(30)
        sig = breakout_signals(bars, BREAKOUT_PARAMS)
        # 突破当天（i=20）收盘价=110 > 前20天最高价100 → 应买入
        assert sig[20] == 1, f"突破信号未触发（sig[20]={sig[20]}，close[20]={bars[20]['close']}）"

    def test_stop_loss_detected(self):
        """跌破日（i >= 25）应有 -1 信号。"""
        bars = _make_breakout_bars(30)
        sig = breakout_signals(bars, BREAKOUT_PARAMS)
        assert -1 in sig[25:], f"止损信号未触发（sells={sig[25:]}）"

    def test_no_volume_filter(self):
        """不要求放量（volume_mult=1.0）时仍能识别突破。"""
        bars = _make_breakout_bars(30)
        params = {**BREAKOUT_PARAMS, "volume_mult": 1.0}
        sig = breakout_signals(bars, params)
        assert sig[20] == 1


class TestTurtle:
    def test_signal_length(self):
        bars = _make_breakout_bars(30)
        sig = turtle_signals(bars, TURTLE_PARAMS)
        assert len(sig) == 30

    def test_signal_values_in_range(self):
        """信号必须只在 {-1, 0, 1} 内。"""
        bars = _make_breakout_bars(30)
        sig = turtle_signals(bars, TURTLE_PARAMS)
        for s in sig:
            assert s in (-1, 0, 1)

    def test_metadata(self):
        from quant.backtest.strategies.trend.turtle import METADATA
        assert METADATA["category"] == "trend"
        assert METADATA["risk_level"] == "high"
