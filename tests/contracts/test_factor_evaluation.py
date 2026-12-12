"""Contracts for factor evaluation: IC, quantile returns, turnover."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.evaluation import (
    FactorEvaluation,
    compute_ic,
    evaluate_factor,
    evaluate_factor_series,
    factor_quantile_returns,
    factor_turnover,
    is_monotonic,
)


def _make_cross_section(n: int = 20, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Create correlated factor values and forward returns."""
    rng = np.random.default_rng(seed)
    factor = pd.Series(rng.normal(0, 1, n), index=[f"s{i}" for i in range(n)])
    noise = pd.Series(rng.normal(0, 0.5, n), index=factor.index)
    returns = factor * 0.1 + noise  # Positive correlation
    return factor, returns


class TestComputeIC:
    def test_positive_correlation(self):
        factor, returns = _make_cross_section()
        ic = compute_ic(factor, returns)
        assert ic > 0.2  # Positive (noise reduces magnitude)

    def test_negative_correlation(self):
        factor, returns = _make_cross_section()
        ic = compute_ic(-factor, returns)
        assert ic < -0.2  # Negative

    def test_no_correlation(self):
        rng = np.random.default_rng(100)
        factor = pd.Series(rng.normal(0, 1, 100), index=[f"s{i}" for i in range(100)])
        returns = pd.Series(rng.normal(0, 1, 100), index=factor.index)
        ic = compute_ic(factor, returns)
        assert abs(ic) < 0.3  # Weak

    def test_insufficient_data(self):
        factor = pd.Series([1.0, 2.0], index=["a", "b"])
        returns = pd.Series([0.1, 0.2], index=["a", "b"])
        assert np.isnan(compute_ic(factor, returns))

    def test_nan_handling(self):
        factor = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0],
                           index=["a", "b", "c", "d", "e"])
        returns = pd.Series([0.1, 0.2, np.nan, 0.4, 0.5],
                            index=["a", "b", "c", "d", "e"])
        ic = compute_ic(factor, returns)
        assert not np.isnan(ic)

    def test_rank_vs_normal(self):
        factor, returns = _make_cross_section()
        ic_rank = compute_ic(factor, returns, method="rank")
        ic_normal = compute_ic(factor, returns, method="normal")
        # Both should be positive but may differ slightly
        assert ic_rank > 0
        assert ic_normal > 0


class TestEvaluateFactorSeries:
    def test_multi_period(self):
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        symbols = [f"s{i}" for i in range(10)]
        rng = np.random.default_rng(42)

        factor_panel = pd.DataFrame(
            rng.normal(0, 1, (50, 10)), index=dates, columns=symbols
        )
        return_panel = factor_panel * 0.1 + pd.DataFrame(
            rng.normal(0, 0.5, (50, 10)), index=dates, columns=symbols
        )

        result = evaluate_factor_series(factor_panel, return_panel, "test_factor")

        assert isinstance(result, FactorEvaluation)
        assert result.factor_name == "test_factor"
        assert result.ic_mean > 0  # Positive correlation
        assert result.icir > 0
        assert result.sample_count == 50
        assert 0 <= result.ic_positive_ratio <= 1

    def test_empty_panels(self):
        result = evaluate_factor_series(
            pd.DataFrame(), pd.DataFrame(), "empty"
        )
        assert result.ic_mean == 0.0
        assert result.sample_count == 0

    def test_icir_positive(self):
        """A consistently good factor should have high ICIR."""
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        symbols = [f"s{i}" for i in range(20)]
        rng = np.random.default_rng(42)

        factor_panel = pd.DataFrame(
            rng.normal(0, 1, (30, 20)), index=dates, columns=symbols
        )
        # Strong, consistent signal
        return_panel = factor_panel * 0.5

        result = evaluate_factor_series(factor_panel, return_panel, "strong")
        assert result.ic_mean > 0.9
        assert result.icir > 1.0  # Very strong
        assert result.p_value < 0.001  # Highly significant


class TestQuantileReturns:
    def test_monotonic_factor(self):
        # Use larger sample and stronger signal for clearer monotonicity
        rng = np.random.default_rng(42)
        n = 200
        factor = pd.Series(np.linspace(0, 10, n), index=[f"s{i}" for i in range(n)])
        noise = pd.Series(rng.normal(0, 0.05, n), index=factor.index)
        returns = factor * 0.1 + noise
        result = factor_quantile_returns(factor, returns, quantiles=5)

        assert len(result) == 5
        assert is_monotonic(result)  # Should be monotonic with strong signal
        # Q5 (highest factor) should have highest return
        assert result.iloc[-1]["mean_return"] > result.iloc[0]["mean_return"]

    def test_insufficient_data(self):
        factor = pd.Series([1.0, 2.0], index=["a", "b"])
        returns = pd.Series([0.1, 0.2], index=["a", "b"])
        result = factor_quantile_returns(factor, returns, quantiles=5)
        assert result.empty

    def test_nan_filtered(self):
        factor = pd.Series([1.0, np.nan, 3.0, 4.0, np.nan],
                           index=["a", "b", "c", "d", "e"])
        returns = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5],
                            index=["a", "b", "c", "d", "e"])
        result = factor_quantile_returns(factor, returns, quantiles=2)
        assert not result.empty
        assert "count" in result.columns


class TestTurnover:
    def test_stable_factor(self):
        """A factor that doesn't change should have low turnover."""
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = [f"s{i}" for i in range(10)]
        # Constant ranking
        factor_panel = pd.DataFrame(
            np.tile(np.arange(10), (10, 1)), index=dates, columns=symbols
        )
        turnover = factor_turnover(factor_panel)
        assert turnover == 0.0  # No change

    def test_chaotic_factor(self):
        """A randomly changing factor should have high turnover."""
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = [f"s{i}" for i in range(10)]
        rng = np.random.default_rng(42)
        factor_panel = pd.DataFrame(
            rng.normal(0, 1, (10, 10)), index=dates, columns=symbols
        )
        turnover = factor_turnover(factor_panel)
        assert turnover > 0.3  # High turnover

    def test_empty(self):
        assert np.isnan(factor_turnover(pd.DataFrame()))


class TestFactorEvaluation:
    def test_frozen(self):
        ev = FactorEvaluation(
            factor_name="t", ic_mean=0.1, ic_std=0.05, icir=2.0,
            ic_positive_ratio=0.8, t_stat=5.0, p_value=0.001, sample_count=100,
        )
        with pytest.raises(AttributeError):
            ev.ic_mean = 0.2


class TestEvaluateFactor:
    def test_single_period(self):
        factor, returns = _make_cross_section()
        ev = evaluate_factor(factor, returns, "single")
        assert ev.sample_count == 1
        assert ev.ic_mean > 0
