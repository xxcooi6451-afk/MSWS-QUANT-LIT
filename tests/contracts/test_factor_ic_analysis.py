"""Contracts for the multi-period industrial IC analysis engine."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.evaluation import (
    ICAnalysis,
    ICPeriodResult,
    compute_confidence_interval,
    compute_ic_analysis,
    compute_ic_series,
    compute_information_ratio_annualized,
    compute_rolling_ic,
    evaluate_ic_significance,
)


def _predictive_market(
    rows: int = 180,
    symbols: int = 12,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=rows, freq="B")
    columns = [f"stock_{i}" for i in range(symbols)]
    factor = pd.DataFrame(
        rng.normal(0.0, 1.0, (rows, symbols)),
        index=dates,
        columns=columns,
    )
    one_day_returns = pd.DataFrame(
        rng.normal(0.0, 0.01, (rows, symbols)),
        index=dates,
        columns=columns,
    )
    one_day_returns += factor.shift(1).fillna(0.0) * 0.02
    prices = 100.0 * (1.0 + one_day_returns).cumprod(axis=0)
    return factor, prices


def test_ic_series_computes_cross_sectional_rank_ic():
    factor, prices = _predictive_market()
    forward_returns = prices.pct_change(1).shift(-1)

    ic_values = compute_ic_series(factor, forward_returns, holding_period=1)

    assert len(ic_values) == len(factor.index) - 1
    assert all(math.isfinite(value) for value in ic_values)
    assert np.mean(ic_values) > 0.2


def test_rolling_ic_waits_for_full_window():
    values = [0.1, 0.2, 0.3, 0.4]

    result = compute_rolling_ic(values, window=3)

    assert result[:2] == [None, None]
    assert result[2] == pytest.approx(0.2)
    assert result[3] == pytest.approx(0.3)


def test_information_ratio_uses_annualization_formula():
    values = [0.1, 0.1, 0.1, 0.1]

    result = compute_information_ratio_annualized(values, periods_per_year=4)

    assert result == pytest.approx(0.0)  # Zero IC volatility gives no stable IR

    varying = [0.1, 0.2, 0.3, 0.4]
    mean = float(np.mean(varying))
    std = float(np.std(varying, ddof=1))
    expected = mean * math.sqrt(4) / std
    assert compute_information_ratio_annualized(
        varying, periods_per_year=4
    ) == pytest.approx(expected)


def test_confidence_interval_and_significance_are_consistent():
    values = [0.1] * 30

    lower, upper = compute_confidence_interval(values)
    t_stat, p_value, significant = evaluate_ic_significance(values)

    assert lower == upper == pytest.approx(0.1)
    assert t_stat == pytest.approx(999.0)
    assert p_value == pytest.approx(0.0001)
    assert significant is True


def test_ic_analysis_reports_all_holding_periods_and_summary():
    factor, prices = _predictive_market()

    analysis = compute_ic_analysis(
        factor,
        prices,
        factor_name="industrial_ic",
        holding_periods=(1, 5, 10),
        rolling_window=30,
    )

    assert isinstance(analysis, ICAnalysis)
    assert analysis.factor_name == "industrial_ic"
    assert [result.holding_period for result in analysis.results] == [1, 5, 10]
    assert all(isinstance(result, ICPeriodResult) for result in analysis.results)
    assert all(result.sample_count > 0 for result in analysis.results)
    assert all(len(result.ic_series) == result.sample_count for result in analysis.results)
    assert all(result.confidence_interval_95[0] <= result.ic_mean <= result.confidence_interval_95[1] for result in analysis.results)
    assert analysis.best_period in (1, 5, 10)
    assert analysis.summary_table["periods_analyzed"] == 3
    assert analysis.summary_table["total_observations"] == sum(
        result.sample_count for result in analysis.results
    )


def test_ic_analysis_handles_negative_factors_by_absolute_icir():
    factor, prices = _predictive_market()
    factor = -factor

    analysis = compute_ic_analysis(
        factor,
        prices,
        holding_periods=(1, 5, 10),
        rolling_window=30,
    )

    best = max(analysis.results, key=lambda result: abs(result.icir))
    assert analysis.best_period == best.holding_period
    assert analysis.summary_table["best_holding_period"] == best.holding_period
    assert analysis.summary_table["best_icir"] == pytest.approx(best.icir)


def test_ic_analysis_empty_inputs_return_safe_result():
    analysis = compute_ic_analysis(
        pd.DataFrame(),
        pd.DataFrame(),
        factor_name="empty",
        holding_periods=(1, 5),
    )

    assert [result.holding_period for result in analysis.results] == [1, 5]
    assert all(result.sample_count == 0 for result in analysis.results)
    assert analysis.best_period == 1
    assert analysis.half_life_days is None
    assert analysis.overall_significant is False
    assert analysis.summary_table["periods_analyzed"] == 2
    assert analysis.summary_table["total_observations"] == 0
