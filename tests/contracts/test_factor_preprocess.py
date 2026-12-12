"""Contracts for factor preprocessing: winsorize, standardize, neutralize."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.evaluation import (
    neutralize,
    preprocess_factor,
    standardize,
    winsorize,
)


def _make_factor(n: int = 100, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0, 1, n), index=[f"s{i}" for i in range(n)])


class TestWinsorize:
    def test_clips_outliers(self):
        factor = _make_factor()
        factor.iloc[0] = 100.0  # Extreme outlier
        factor.iloc[-1] = -100.0

        result = winsorize(factor, n_std=3)
        assert result.iloc[0] < 100.0
        assert result.iloc[-1] > -100.0

    def test_normal_values_unchanged(self):
        factor = _make_factor()
        result = winsorize(factor, n_std=3)

        # Most values (within 3σ) should be identical
        unchanged = (result == factor).sum() / len(factor)
        assert unchanged > 0.95

    def test_zero_std(self):
        factor = pd.Series([5.0] * 10)
        result = winsorize(factor)
        assert (result == 5.0).all()

    def test_custom_n_std(self):
        factor = _make_factor()
        result_2 = winsorize(factor, n_std=2)
        result_3 = winsorize(factor, n_std=3)
        # Tighter clipping should produce a narrower range
        assert result_2.max() <= result_3.max()


class TestStandardize:
    def test_mean_zero_std_one(self):
        factor = _make_factor()
        result = standardize(factor)

        assert abs(result.mean()) < 0.001
        assert abs(result.std() - 1.0) < 0.001

    def test_zero_std(self):
        factor = pd.Series([5.0] * 10)
        result = standardize(factor)
        assert (result == 0).all()

    def test_preserves_ranking(self):
        factor = _make_factor()
        result = standardize(factor)
        # Standardization should not change the ranking
        assert list(result.rank()) == list(factor.rank())


class TestNeutralize:
    def test_removes_industry_effect(self):
        n = 50
        industry = pd.Series(
            ["tech"] * 25 + ["finance"] * 25,
            index=[f"s{i}" for i in range(n)],
        )
        rng = np.random.default_rng(42)
        raw = pd.Series(rng.normal(0, 1, n), index=industry.index)
        # Add industry bias
        factor = raw + industry.map({"tech": 2.0, "finance": -2.0})

        result = neutralize(factor, industry=industry)

        # After neutralization, mean per industry should be similar
        tech_mean = result[industry == "tech"].mean()
        fin_mean = result[industry == "finance"].mean()
        assert abs(tech_mean - fin_mean) < 2.0  # Industry effect significantly reduced

    def test_removes_size_effect(self):
        n = 50
        symbols = [f"s{i}" for i in range(n)]
        rng = np.random.default_rng(42)
        market_cap = pd.Series(
            np.exp(rng.normal(10, 2, n)), index=symbols
        )
        raw = pd.Series(rng.normal(0, 1, n), index=symbols)
        # Add size bias
        factor = raw + np.log(market_cap) * 0.5

        result = neutralize(factor, market_cap=market_cap)

        # Correlation with market cap should be reduced
        corr_before = abs(factor.corr(np.log(market_cap)))
        corr_after = abs(result.corr(np.log(market_cap)))
        assert corr_after < corr_before

    def test_no_regressors(self):
        factor = _make_factor()
        result = neutralize(factor)
        # Without regressors, should return unchanged
        assert (result == factor).all()


class TestPreprocessFactor:
    def test_winsorize_plus_standardize(self):
        factor = _make_factor()
        factor.iloc[0] = 50.0  # Outlier

        result = preprocess_factor(factor, method="winsorize+standardize")

        # After preprocessing: no extreme outliers + standardized
        assert abs(result.mean()) < 0.01
        assert abs(result.std() - 1.0) < 0.01
        assert result.max() < 10.0  # Outlier significantly reduced from 50

    def test_winsorize_only(self):
        factor = _make_factor()
        result = preprocess_factor(factor, method="winsorize")
        # Should clip but not standardize
        assert abs(result.mean()) > 0.01  # Not centered

    def test_standardize_only(self):
        factor = _make_factor()
        result = preprocess_factor(factor, method="standardize")
        assert abs(result.mean()) < 0.001

    def test_none_method(self):
        factor = _make_factor()
        result = preprocess_factor(factor, method="none")
        assert (result == factor).all()

    def test_invalid_method(self):
        factor = _make_factor()
        with pytest.raises(ValueError):
            preprocess_factor(factor, method="invalid_step")

    def test_full_pipeline_with_neutralize(self):
        n = 50
        symbols = [f"s{i}" for i in range(n)]
        industry = pd.Series(
            ["tech"] * 25 + ["bank"] * 25, index=symbols
        )
        rng = np.random.default_rng(42)
        factor = pd.Series(rng.normal(0, 1, n), index=symbols)
        factor += industry.map({"tech": 5.0, "bank": -5.0})  # Industry bias
        factor.iloc[0] = 100.0  # Outlier

        result = preprocess_factor(
            factor,
            industry=industry,
            method="winsorize+standardize+neutralize",
        )

        # Industry effect should be reduced
        tech_mean = result[industry == "tech"].mean()
        bank_mean = result[industry == "bank"].mean()
        assert abs(tech_mean - bank_mean) < 1.0
