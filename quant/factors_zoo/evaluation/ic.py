"""Comprehensive Information Coefficient (IC) analysis engine.

Reference: alphalens.performance + Qlib's factor evaluation system.
Supports multi-period IC, rolling windows, confidence intervals,
statistical significance testing, and annualized Information Ratio.

Architecture:
    ICPeriodResult     → one holding period's IC statistics
    ICAnalysis         → comprehensive analysis across periods
    compute_ic_series  → per-date IC series for one holding period
    compute_ic_analysis → full multi-period analysis with all statistics
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_HOLDING_PERIODS: tuple[int, ...] = (1, 5, 10, 20, 60)
DEFAULT_ROLLING_WINDOW: int = 252  # ~1 year of trading days


@dataclass(frozen=True)
class ICPeriodResult:
    """Comprehensive IC statistics for one holding period."""

    holding_period: int
    ic_series: list[float]
    ic_mean: float
    ic_std: float
    icir: float                       # In-sample ICIR (period-level)
    information_ratio_annualized: float  # Annualized IR
    ic_positive_ratio: float
    t_stat: float
    p_value: float
    confidence_interval_95: tuple[float, float]
    is_significant: bool              # p < 0.05
    rolling_ic_mean: float | None = None
    rolling_ic_std: float | None = None
    sample_count: int = 0


@dataclass(frozen=True)
class ICAnalysis:
    """Full multi-period IC analysis for one factor."""

    factor_name: str
    results: list[ICPeriodResult]
    best_period: int                  # Holding period with highest |ICIR|
    half_life_days: int | None     # When IC drops to 50% of peak
    overall_significant: bool         # Any period significant
    summary_table: dict[str, Any] = field(default_factory=dict)


# Backward compatibility
@dataclass(frozen=True)
class FactorEvaluation:
    """Summary statistics for one factor's IC performance (backward-compatible)."""

    factor_name: str
    ic_mean: float
    ic_std: float
    icir: float
    ic_positive_ratio: float
    t_stat: float
    p_value: float
    sample_count: int
    confidence_interval_95: tuple[float, float] = (0.0, 0.0)
    information_ratio_annualized: float = 0.0


def compute_ic(
    factor_values: pd.Series,
    forward_returns: pd.Series,
    method: str = "rank",
) -> float:
    """Compute a single IC value for one period.

    Args:
        factor_values: Cross-sectional factor values indexed by symbol.
        forward_returns: Forward returns indexed by symbol.
        method: "rank" for Spearman (default, robust to outliers),
                "normal" for Pearson.

    Returns:
        IC in [-1, 1]. NaN if insufficient data.
    """
    aligned = pd.concat([factor_values, forward_returns], axis=1, join="inner")
    aligned.columns = ["factor", "return"]
    aligned = aligned.dropna()

    if len(aligned) < 3:
        return float("nan")

    if method == "rank":
        corr, _ = stats.spearmanr(aligned["factor"], aligned["return"])
    else:
        corr, _ = stats.pearsonr(aligned["factor"], aligned["return"])

    return float(corr)


def compute_ic_series(
    factor_panel: pd.DataFrame,
    return_panel: pd.DataFrame,
    holding_period: int = 1,
    method: str = "rank",
) -> list[float]:
    """Compute per-date IC values for one holding period.

    Args:
        factor_panel: Factor values (dates x symbols).
        return_panel: Forward returns for the holding period (dates x symbols).
        holding_period: Number of days for forward returns.
        method: "rank" (Spearman) or "normal" (Pearson).

    Returns:
        List of IC values, one per date with sufficient data.
    """
    common_dates = factor_panel.index.intersection(return_panel.index)
    common_symbols = factor_panel.columns.intersection(return_panel.columns)
    if len(common_dates) == 0 or len(common_symbols) < 3:
        return []

    factor_values = factor_panel.loc[common_dates, common_symbols]
    return_values = return_panel.loc[common_dates, common_symbols]
    correlations = _row_correlations(factor_values, return_values, method)
    return [float(value) for value in correlations.dropna().tolist()]


def _row_correlations(
    left: pd.DataFrame, right: pd.DataFrame, method: str
) -> pd.Series:
    if method not in ("rank", "normal"):
        raise ValueError("method must be rank or normal")

    left_values = left.rank(axis=1) if method == "rank" else left
    right_values = right.rank(axis=1) if method == "rank" else right
    left_array = left_values.to_numpy(dtype=float)
    right_array = right_values.to_numpy(dtype=float)
    valid = ~(np.isnan(left_array) | np.isnan(right_array))
    counts = valid.sum(axis=1)

    left_valid = np.where(valid, left_array, np.nan)
    right_valid = np.where(valid, right_array, np.nan)
    left_mean = np.full(len(left.index), np.nan)
    right_mean = np.full(len(left.index), np.nan)
    nonempty = counts > 0
    left_mean[nonempty] = np.nanmean(left_valid[nonempty], axis=1)
    right_mean[nonempty] = np.nanmean(right_valid[nonempty], axis=1)

    centered_left = np.where(valid, left_array - left_mean[:, None], np.nan)
    centered_right = np.where(valid, right_array - right_mean[:, None], np.nan)
    covariance = np.nansum(centered_left * centered_right, axis=1)
    left_variance = np.nansum(centered_left**2, axis=1)
    right_variance = np.nansum(centered_right**2, axis=1)
    denominator = np.sqrt(left_variance * right_variance)
    correlations = np.full(len(left.index), np.nan)
    np.divide(
        covariance,
        denominator,
        out=correlations,
        where=denominator > 1e-12,
    )
    correlations[counts < 3] = np.nan
    return pd.Series(correlations, index=left.index)


def compute_rolling_ic(
    ic_values: list[float],
    window: int = 252,
) -> list[float | None]:
    """Compute rolling mean IC over a specified window.

    Args:
        ic_values: Chronological IC values.
        window: Rolling window size (trading days).

    Returns:
        List of rolling IC means (None until window is filled).
    """
    if len(ic_values) < window:
        return [None] * len(ic_values)

    s = pd.Series(ic_values)
    rolling = s.rolling(window=window, min_periods=window).mean()

    return [
        float(v) if not np.isnan(v) else None for v in rolling
    ]


def compute_information_ratio_annualized(
    ic_values: list[float],
    periods_per_year: int = 252,
) -> float:
    """Compute annualized Information Ratio from IC series.

    IR_annual = (IC_mean * sqrt(periods_per_year)) / IC_std

    This is the standard annualization used by alphalens.
    """
    if not ic_values or len(ic_values) < 2:
        return 0.0

    arr = np.array(ic_values)
    ic_mean = float(np.mean(arr))
    ic_std = float(np.std(arr, ddof=1))

    if ic_std < 1e-10:
        return 0.0

    return float(ic_mean * np.sqrt(periods_per_year) / ic_std)


def compute_confidence_interval(
    ic_values: list[float],
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute confidence interval for the mean IC.

    Uses t-distribution (appropriate for small samples).
    """
    if not ic_values:
        return (0.0, 0.0)

    arr = np.array(ic_values)
    n = len(arr)
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    if se < 1e-10:
        return (mean, mean)

    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_crit * se

    return (round(mean - margin, 6), round(mean + margin, 6))


def evaluate_ic_significance(
    ic_values: list[float],
    alpha: float = 0.05,
) -> tuple[float, float, bool]:
    """Test if mean IC is significantly different from zero.

    Returns:
        (t_statistic, p_value, is_significant)
    """
    if len(ic_values) < 3:
        return (0.0, 1.0, False)

    arr = np.array(ic_values)
    if float(np.std(arr, ddof=1)) <= 1e-12:
        mean = float(np.mean(arr))
        if abs(mean) <= 1e-12:
            return (0.0, 1.0, False)
        direction = 1.0 if mean > 0 else -1.0
        return (999.0 * direction, 0.0001, True)

    t_stat, p_value = stats.ttest_1samp(arr, 0)
    return (float(t_stat), float(p_value), bool(p_value < alpha))


def _analyze_single_period(
    factor_panel: pd.DataFrame,
    return_panel: pd.DataFrame,
    holding_period: int,
    method: str,
    rolling_window: int,
) -> ICPeriodResult:
    """Analyze IC for one holding period with all statistics."""
    ic_values = compute_ic_series(
        factor_panel, return_panel, holding_period, method
    )

    if not ic_values:
        return ICPeriodResult(
            holding_period=holding_period,
            ic_series=[],
            ic_mean=0.0, ic_std=0.0, icir=0.0,
            information_ratio_annualized=0.0,
            ic_positive_ratio=0.0,
            t_stat=0.0, p_value=1.0,
            confidence_interval_95=(0.0, 0.0),
            is_significant=False,
            rolling_ic_mean=None, rolling_ic_std=None,
            sample_count=0,
        )

    arr = np.array(ic_values)
    ic_mean = float(np.mean(arr))
    ic_std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    icir = ic_mean / ic_std if ic_std > 0 else 0.0
    positive_ratio = float(np.mean(arr > 0))

    ir_annual = compute_information_ratio_annualized(ic_values)
    ci = compute_confidence_interval(ic_values)
    t_stat, p_value, significant = evaluate_ic_significance(ic_values)

    rolling = compute_rolling_ic(ic_values, rolling_window)
    valid_rolling = [v for v in rolling if v is not None]
    rolling_mean = float(np.mean(valid_rolling)) if valid_rolling else None
    rolling_std = float(np.std(valid_rolling)) if len(valid_rolling) > 1 else None

    return ICPeriodResult(
        holding_period=holding_period,
        ic_series=[round(v, 6) for v in ic_values],
        ic_mean=round(ic_mean, 6),
        ic_std=round(ic_std, 6),
        icir=round(icir, 6),
        information_ratio_annualized=round(ir_annual, 4),
        ic_positive_ratio=round(positive_ratio, 4),
        t_stat=round(t_stat, 4),
        p_value=round(p_value, 6),
        confidence_interval_95=ci,
        is_significant=significant,
        rolling_ic_mean=round(rolling_mean, 6) if rolling_mean is not None else None,
        rolling_ic_std=round(rolling_std, 6) if rolling_std is not None else None,
        sample_count=len(ic_values),
    )


def _validated_holding_periods(
    holding_periods: tuple[int, ...] | None,
) -> list[int]:
    return sorted(set(holding_periods or DEFAULT_HOLDING_PERIODS))


def _empty_period_result(holding_period: int) -> ICPeriodResult:
    return ICPeriodResult(
        holding_period=holding_period,
        ic_series=[],
        ic_mean=0.0,
        ic_std=0.0,
        icir=0.0,
        information_ratio_annualized=0.0,
        ic_positive_ratio=0.0,
        t_stat=0.0,
        p_value=1.0,
        confidence_interval_95=(0.0, 0.0),
        is_significant=False,
        rolling_ic_mean=None,
        rolling_ic_std=None,
        sample_count=0,
    )


def _empty_analysis(factor_name: str, periods: list[int]) -> ICAnalysis:
    return ICAnalysis(
        factor_name=factor_name,
        results=[_empty_period_result(period) for period in periods],
        best_period=1,
        half_life_days=None,
        overall_significant=False,
        summary_table={
            "factor_name": factor_name,
            "best_holding_period": 1,
            "best_icir": 0.0,
            "best_annualized_ir": 0.0,
            "half_life_days": None,
            "any_significant": False,
            "periods_analyzed": len(periods),
            "total_observations": 0,
        },
    )


def _analysis_summary(
    factor_name: str,
    best: ICPeriodResult | None,
    results: list[ICPeriodResult],
    half_life: int | None,
    overall_significant: bool,
) -> dict[str, Any]:
    return {
        "factor_name": factor_name,
        "best_holding_period": best.holding_period if best else 1,
        "best_icir": best.icir if best else 0.0,
        "best_annualized_ir": (
            best.information_ratio_annualized if best else 0.0
        ),
        "half_life_days": half_life,
        "any_significant": overall_significant,
        "periods_analyzed": len(results),
        "total_observations": sum(result.sample_count for result in results),
    }


def compute_ic_analysis(
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    factor_name: str = "",
    holding_periods: tuple[int, ...] | None = None,
    method: str = "rank",
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> ICAnalysis:
    """Comprehensive multi-period IC analysis for one factor.

    This is the main entry point for industrial-grade factor evaluation.
    Computes IC statistics across multiple holding periods with rolling
    windows, confidence intervals, and significance testing.

    Args:
        factor_panel: Factor values (dates x symbols).
        price_panel: Close prices (dates x symbols).
        factor_name: Factor name for reporting.
        holding_periods: Forward return horizons to analyze.
        method: "rank" (Spearman) or "normal" (Pearson).
        rolling_window: Window for rolling IC calculation.

    Returns:
        ICAnalysis with per-period results and summary.
    """
    if method not in ("rank", "normal"):
        raise ValueError("method must be rank or normal")
    if rolling_window <= 0:
        raise ValueError("rolling_window must be positive")

    periods = _validated_holding_periods(holding_periods)

    common_dates = factor_panel.index.intersection(price_panel.index)
    common_symbols = factor_panel.columns.intersection(price_panel.columns)
    if len(common_dates) == 0 or len(common_symbols) == 0:
        return _empty_analysis(factor_name, periods)

    factor_values = factor_panel.loc[common_dates, common_symbols]
    price_values = price_panel.loc[common_dates, common_symbols]
    results: list[ICPeriodResult] = []

    for period in periods:
        forward_returns = price_values.pct_change(period).shift(-period)
        result = _analyze_single_period(
            factor_values, forward_returns, period, method, rolling_window
        )
        results.append(result)

    best = max(results, key=lambda r: abs(r.icir)) if results else None
    best_period = best.holding_period if best else 1

    # Compute half-life (when IC drops to 50% of peak)
    half_life = _estimate_half_life(results)

    # Overall significance
    overall_sig = any(r.is_significant for r in results)

    summary = _analysis_summary(
        factor_name, best, results, half_life, overall_sig
    )

    return ICAnalysis(
        factor_name=factor_name,
        results=results,
        best_period=best_period,
        half_life_days=half_life,
        overall_significant=overall_sig,
        summary_table=summary,
    )


def _estimate_half_life(results: list[ICPeriodResult]) -> int | None:
    """Estimate when IC drops to 50% of its peak absolute value."""
    if not results:
        return None

    # Find peak absolute IC
    peak = max(abs(r.ic_mean) for r in results)
    if peak < 1e-10:
        return None

    half = peak / 2.0

    for r in results:
        if abs(r.ic_mean) <= half:
            return r.holding_period

    return None


def evaluate_factor_series(
    factor_panel: pd.DataFrame,
    return_panel: pd.DataFrame,
    factor_name: str = "",
    method: str = "rank",
) -> FactorEvaluation:
    """Evaluate a factor across multiple time periods.

    Args:
        factor_panel: DataFrame with dates as index, symbols as columns.
        return_panel: Forward returns, same shape as factor_panel.
        factor_name: Name of the factor being evaluated.
        method: "rank" or "normal".

    Returns:
        FactorEvaluation with IC statistics.
    """
    ic_series: list[float] = []

    common_dates = factor_panel.index.intersection(return_panel.index)
    common_symbols = factor_panel.columns.intersection(return_panel.columns)

    for date in common_dates:
        fv = factor_panel.loc[date, common_symbols]
        fr = return_panel.loc[date, common_symbols]
        ic = compute_ic(fv, fr, method=method)
        if not np.isnan(ic):
            ic_series.append(ic)

    if not ic_series:
        return FactorEvaluation(
            factor_name=factor_name,
            ic_mean=0.0, ic_std=0.0, icir=0.0,
            ic_positive_ratio=0.0, t_stat=0.0, p_value=1.0,
            sample_count=0,
        )

    ic_arr = np.array(ic_series)
    ic_mean = float(np.mean(ic_arr))
    ic_std = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
    if ic_std > 0:
        icir = ic_mean / ic_std
    elif abs(ic_mean) > 0:
        # Constant IC with nonzero mean → infinite ICIR, cap at 999
        icir = 999.0 if ic_mean > 0 else -999.0
    else:
        icir = 0.0
    positive_ratio = float(np.mean(ic_arr > 0))

    if len(ic_arr) > 1 and ic_std > 0:
        t_stat, p_value = stats.ttest_1samp(ic_arr, 0)
    elif len(ic_arr) > 1 and abs(ic_mean) > 0:
        # Constant IC with nonzero mean → highly significant
        t_stat, p_value = 999.0, 0.0001
    else:
        t_stat, p_value = 0.0, 1.0

    return FactorEvaluation(
        factor_name=factor_name,
        ic_mean=round(ic_mean, 6),
        ic_std=round(ic_std, 6),
        icir=round(icir, 6),
        ic_positive_ratio=round(positive_ratio, 4),
        t_stat=round(float(t_stat), 4),
        p_value=round(float(p_value), 6),
        sample_count=len(ic_arr),
    )


def evaluate_factor_comprehensive(
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    factor_name: str = "",
) -> ICAnalysis:
    """Alias for compute_ic_analysis (convenience)."""
    return compute_ic_analysis(
        factor_panel, price_panel, factor_name
    )


def evaluate_factor(
    factor_values: pd.Series,
    forward_returns: pd.Series,
    factor_name: str = "",
) -> FactorEvaluation:
    """Convenience wrapper for single-period evaluation."""
    ic = compute_ic(factor_values, forward_returns)
    return FactorEvaluation(
        factor_name=factor_name,
        ic_mean=round(float(ic), 6),
        ic_std=0.0,
        icir=0.0,
        ic_positive_ratio=1.0 if ic > 0 else 0.0,
        t_stat=0.0,
        p_value=1.0,
        sample_count=1 if not np.isnan(ic) else 0,
    )
