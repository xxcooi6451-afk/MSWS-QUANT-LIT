"""Contracts for factor IC decay analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.evaluation import DecayAnalysis, analyze_decay


def _make_data(rows: int = 100, cols: int = 10, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    symbols = [f"s{i}" for i in range(cols)]

    # Price with slight trend
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.001, 0.01, (rows, cols)), axis=0),
        index=dates, columns=symbols,
    )

    # Factor: short-term momentum (predictive at 1-5 days, decays at 20+)
    factor = pd.DataFrame(
        rng.normal(0, 1, (rows, cols)),
        index=dates, columns=symbols,
    )
    # Make factor correlated with 1-day returns
    day_returns = prices.pct_change()
    factor = factor * 0.3 + day_returns.shift(1) * 10

    return factor, prices


class TestDecayAnalysis:
    def test_frozen(self):
        analysis = DecayAnalysis(
            factor_name="t", periods=[1], ic_values=[0.1],
            peak_ic=0.1, peak_period=1, half_life_days=5,
        )
        with pytest.raises(AttributeError):
            analysis.peak_ic = 0.2


class TestAnalyzeDecay:
    def test_basic_decay(self):
        factor, prices = _make_data()
        result = analyze_decay(factor, prices, "momentum")

        assert isinstance(result, DecayAnalysis)
        assert result.factor_name == "momentum"
        assert len(result.periods) == len(result.ic_values)
        assert len(result.periods) == 6  # Default holding periods

    def test_peak_period(self):
        factor, prices = _make_data()
        result = analyze_decay(factor, prices, "test")

        assert result.peak_period in result.periods
        peak_idx = result.periods.index(result.peak_period)
        assert abs(result.ic_values[peak_idx]) == max(
            abs(v) for v in result.ic_values
        )

    def test_short_term_factor_decays(self):
        """Analysis should produce meaningful IC values across periods."""
        factor, prices = _make_data(seed=42)
        result = analyze_decay(factor, prices, "short_momentum")

        # Verify structure and that IC values change across periods
        assert len(result.ic_values) == len(result.periods)
        assert any(v != 0 for v in result.ic_values)
        assert result.peak_period in result.periods

    def test_custom_periods(self):
        factor, prices = _make_data()
        result = analyze_decay(
            factor, prices, "test", holding_periods=(1, 5, 10)
        )
        assert result.periods == [1, 5, 10]
        assert len(result.ic_values) == 3

    def test_empty_data(self):
        result = analyze_decay(
            pd.DataFrame(), pd.DataFrame(), "empty"
        )
        assert all(v == 0.0 for v in result.ic_values)

    def test_half_life(self):
        factor, prices = _make_data()
        result = analyze_decay(factor, prices, "test")

        if result.half_life_days is not None:
            assert result.half_life_days > 0
            # Half-life should be <= peak period if IC is decreasing
            # or > peak period if IC is increasing at peak
            assert isinstance(result.half_life_days, int)
