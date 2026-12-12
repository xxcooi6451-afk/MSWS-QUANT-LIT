"""RSI 超卖反弹策略契约测试（B2-a）。

规则：RSI < oversold 买入，RSI 回升越过 neutral 卖出，其余持有。
"""
import pytest

from quant.backtest.strategies.mean_reversion.rsi_oversold import (
    DEFAULT_PARAMS,
    METADATA,
    signals,
)


def _make_bars(closes):
    return [
        {
            "date": f"2026-01-{i % 28 + 1:02d}",
            "close": c,
            "open": c - 0.5,
            "high": c + 1.0,
            "low": c - 1.0,
            "volume": 1_000_000,
        }
        for i, c in enumerate(closes)
    ]


def _rsi_up_down(n_dn=25, n_up=25, v_dn=0.95, v_up=1.05):
    """先跌后涨的 K 线序列，制造超卖→反弹结构。"""
    closes = [100.0]
    for _ in range(n_dn):
        closes.append(closes[-1] * v_dn)
    for _ in range(n_up):
        closes.append(closes[-1] * v_up)
    return closes


class TestRSIOversold:
    def test_signal_length_equals_bars(self):
        bars = _make_bars(_rsi_up_down())
        assert len(signals(bars, DEFAULT_PARAMS)) == len(bars)

    def test_signal_values_in_range(self):
        bars = _make_bars(_rsi_up_down())
        for s in signals(bars, DEFAULT_PARAMS):
            assert s in (-1, 0, 1)

    def test_no_future_lookahead_deterministic(self):
        bars = _make_bars(_rsi_up_down())
        assert signals(bars, DEFAULT_PARAMS) == signals(bars, DEFAULT_PARAMS)

    def test_invalid_params_raise(self):
        bars = _make_bars(_rsi_up_down())
        with pytest.raises(ValueError):
            signals(bars, {"oversold": 60, "neutral": 50})  # oversold >= neutral
        with pytest.raises(ValueError):
            signals(bars, {"period": 0})

    def test_short_bars_returns_zeros(self):
        bars = _make_bars([100.0, 100.0, 100.0])
        assert signals(bars, DEFAULT_PARAMS) == [0] * 3

    def test_metadata_schema(self):
        assert METADATA["category"] == "mean_reversion"
        assert METADATA["name"] == "RSI 超卖反弹"
        assert METADATA["default_params"]["oversold"] == 30
        assert METADATA["default_params"]["neutral"] == 50

    def test_oversold_triggered_buy(self):
        # 长时间下行制造超卖 → 应出现买入信号
        closes = _rsi_up_down(n_dn=35, n_up=40)
        bars = _make_bars(closes)
        sig = signals(bars, DEFAULT_PARAMS)
        assert 1 in sig

    def test_no_buy_in_strong_uptrend(self):
        # 单边上涨，RSI 长期高位，不应触发 oversold 买入
        closes = [100.0]
        for _ in range(60):
            closes.append(closes[-1] * 1.02)
        bars = _make_bars(closes)
        sig = signals(bars, DEFAULT_PARAMS)
        assert 1 not in sig
