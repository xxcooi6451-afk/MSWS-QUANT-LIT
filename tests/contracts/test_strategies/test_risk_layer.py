"""风控层单元测试。"""
import pytest

from quant.backtest.strategies.risk.position_sizing import (
    DEFAULT_PARAMS as KELLY_PARAMS,
)
from quant.backtest.strategies.risk.position_sizing import (
    position_size,
)
from quant.backtest.strategies.risk.stop_loss import (
    DEFAULT_PARAMS,
    apply_stop_loss,
)


def _make_up_then_down_bars(n: int = 30):
    """前 15 天涨 20%，后 15 天跌 25%（应触发止损）。"""
    bars = []
    for i in range(n):
        if i < 15:
            close = 100 + i * 1.4    # 涨到 120
        else:
            close = 120 - (i - 14) * 2  # 跌到 92
        bars.append({
            "date": f"2024-01-{i + 1:02d}",
            "close": close,
            "open": close - 0.5,
            "high": close + 1,
            "low": close - 1,
            "volume": 1000000,
        })
    return bars


class TestStopLoss:
    def test_no_position_no_change(self):
        """无持仓时信号不变。"""
        bars = _make_up_then_down_bars(30)
        sigs = [0] * 30
        out = apply_stop_loss(bars, sigs, DEFAULT_PARAMS)
        assert out == sigs

    def test_fixed_stop_loss_triggers(self):
        """固定止损应触发卖出。"""
        bars = _make_up_then_down_bars(30)
        sigs = [0] * 30
        sigs[0] = 1     # 第 1 天买入
        out = apply_stop_loss(bars, sigs, DEFAULT_PARAMS)
        assert -1 in out

    def test_trailing_stop_triggers(self):
        """跟踪止损应触发卖出。"""
        bars = _make_up_then_down_bars(30)
        sigs = [0] * 30
        sigs[0] = 1
        params = {**DEFAULT_PARAMS, "fixed_stop_pct": 0.50, "trailing_stop_pct": 0.05}
        out = apply_stop_loss(bars, sigs, params)
        assert -1 in out

    def test_profit_take_triggers(self):
        """止盈应触发卖出。"""
        bars = _make_up_then_down_bars(30)
        sigs = [0] * 30
        sigs[0] = 1     # 买入 100
        params = {**DEFAULT_PARAMS, "profit_take_pct": 0.10, "fixed_stop_pct": 0.99}
        out = apply_stop_loss(bars, sigs, params)
        # 价格从 100 涨到 110 应触发 10% 止盈
        assert -1 in out

    def test_length_mismatch_raises(self):
        """bars 与 signals 长度不一致 → ValueError。"""
        bars = _make_up_then_down_bars(30)
        sigs = [0] * 20
        with pytest.raises(ValueError):
            apply_stop_loss(bars, sigs)


class TestKellyPosition:
    def test_high_win_rate_large_position(self):
        """高胜率+高盈亏比 → 大仓位。"""
        size = position_size({
            "win_rate": 0.7, "avg_win": 0.20, "avg_loss": 0.05, "fraction": 1.0,
        })
        assert size > 0.5

    def test_low_win_rate_small_position(self):
        """低胜率 → 小仓位或 0。"""
        size = position_size({
            "win_rate": 0.4, "avg_win": 0.10, "avg_loss": 0.05, "fraction": 0.25,
        })
        # 凯利值可能为负，被截断到 0
        assert 0 <= size <= 1

    def test_invalid_win_rate_raises(self):
        with pytest.raises(ValueError):
            position_size({"win_rate": 1.5})

    def test_negative_win_rate_raises(self):
        with pytest.raises(ValueError):
            position_size({"win_rate": 0})

    def test_default_quarter_kelly(self):
        """默认 1/4 凯利：win_rate=0.55, avg_win=0.10, avg_loss=0.05
        R = 2, kelly = 0.55 - 0.45/2 = 0.325
        0.325 * 0.25 ≈ 0.0812
        """
        size = position_size(KELLY_PARAMS)
        assert 0.05 < size < 0.15

    def test_apply_to_signals(self):
        """apply_to_signals 应正确调整信号强度。"""
        from quant.backtest.strategies.risk.position_sizing import apply_to_signals
        bars = _make_up_then_down_bars(30)
        sigs = [1, -1, 0, 0]
        out = apply_to_signals(bars, sigs, KELLY_PARAMS)
        # 第一个买入 → 1（仓位不大时）或 2（仓位大时）
        assert out[0] in (1, 2)
        assert out[1] == -1
        assert out[2] == 0
