"""PE 估值带策略契约测试（B2-a）。

规则：pe < 下轨买入，pe > 上轨卖出，其余持有；
上下轨 = 滚动 N 日 PE 均值 ± k×std。
依赖 bar 自带 `pe` 键（调用方提供），缺失抛 ValueError。
"""
import pytest

from quant.backtest.strategies.mean_reversion.pe_band import (
    DEFAULT_PARAMS,
    METADATA,
    signals,
)


def _make_pe_bars(pes, closes=None):
    closes = closes if closes is not None else [100.0] * len(pes)
    return [
        {
            "date": f"2026-01-{i % 28 + 1:02d}",
            "close": closes[i],
            "open": closes[i] - 0.5,
            "high": closes[i] + 1.0,
            "low": closes[i] - 1.0,
            "volume": 1_000_000,
            "pe": pes[i],
        }
        for i in range(len(pes))
    ]


class TestPeBand:
    def test_signal_length_equals_bars(self):
        bars = _make_pe_bars([15.0] * 60)
        assert len(signals(bars, DEFAULT_PARAMS)) == len(bars)

    def test_signal_values_in_range(self):
        bars = _make_pe_bars([15.0] * 60)
        for s in signals(bars, DEFAULT_PARAMS):
            assert s in (-1, 0, 1)

    def test_missing_pe_raises(self):
        bars = [
            {"date": "2026-01-01", "close": 100.0, "open": 99.5,
             "high": 101.0, "low": 99.0, "volume": 1000}
        ]
        with pytest.raises(ValueError):
            signals(bars, DEFAULT_PARAMS)

    def test_low_pe_triggers_buy(self):
        # 前期高 PE 稳定，突然 PE 跳水到下轨之下 → 低估值买入
        pes = [20.0] * 25 + [8.0] * 40
        bars = _make_pe_bars(pes)
        sig = signals(bars, DEFAULT_PARAMS)
        assert 1 in sig

    def test_high_pe_triggers_sell(self):
        # 前期低 PE 稳定，突然 PE 冲到上轨之上 → 高估值卖出
        pes = [12.0] * 25 + [35.0] * 40
        bars = _make_pe_bars(pes)
        sig = signals(bars, DEFAULT_PARAMS)
        assert -1 in sig

    def test_invalid_params_raise(self):
        bars = _make_pe_bars([15.0] * 40)
        with pytest.raises(ValueError):
            signals(bars, {"period": 0})
        with pytest.raises(ValueError):
            signals(bars, {"k": -1.0})

    def test_short_bars_returns_zeros(self):
        bars = _make_pe_bars([15.0] * 5)
        assert signals(bars, DEFAULT_PARAMS) == [0] * 5

    def test_flat_pe_returns_zeros(self):
        bars = _make_pe_bars([15.0] * 60)
        assert signals(bars, DEFAULT_PARAMS) == [0] * 60

    def test_metadata_schema(self):
        assert METADATA["category"] == "mean_reversion"
        assert METADATA["name"] == "PE 估值带"
        assert METADATA["default_params"]["period"] == 20
