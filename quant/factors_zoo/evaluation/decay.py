"""Factor IC decay analysis across different holding periods (reference: alphalens)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_HOLDING_PERIODS: tuple[int, ...] = (1, 3, 5, 10, 20, 60)


def _row_spearman(
    left: pd.DataFrame, right: pd.DataFrame
) -> pd.Series:
    """Compute one Spearman IC per row without a Python-level date loop."""
    left_ranks = left.rank(axis=1).to_numpy(dtype=float)
    right_ranks = right.rank(axis=1).to_numpy(dtype=float)
    valid = ~(np.isnan(left_ranks) | np.isnan(right_ranks))
    counts = valid.sum(axis=1)

    left_valid = np.where(valid, left_ranks, np.nan)
    right_valid = np.where(valid, right_ranks, np.nan)
    left_mean = np.full(len(left.index), np.nan)
    right_mean = np.full(len(left.index), np.nan)
    nonempty = counts > 0
    left_mean[nonempty] = np.nanmean(left_valid[nonempty], axis=1)
    right_mean[nonempty] = np.nanmean(right_valid[nonempty], axis=1)

    centered_left = np.where(
        valid, left_ranks - left_mean[:, None], np.nan
    )
    centered_right = np.where(
        valid, right_ranks - right_mean[:, None], np.nan
    )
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
    return pd.Series(correlations, index=left.index)


@dataclass(frozen=True)
class DecayAnalysis:
    """Factor IC decay across holding periods."""

    factor_name: str
    periods: list[int]
    ic_values: list[float]
    peak_ic: float
    peak_period: int
    half_life_days: int | None


def analyze_decay(
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    factor_name: str = "",
    holding_periods: tuple[int, ...] | None = None,
) -> DecayAnalysis:
    """Analyze how factor IC decays over different holding periods.

    Args:
        factor_panel: Factor values (dates x symbols).
        price_panel: Close prices (dates x symbols), same index.
        factor_name: Name for reporting.
        holding_periods: Forward return horizons to test.

    Returns:
        DecayAnalysis with IC per period and half-life.
    """
    periods = list(holding_periods or DEFAULT_HOLDING_PERIODS)
    ic_values: list[float] = []

    common_dates = factor_panel.index.intersection(price_panel.index)
    common_symbols = factor_panel.columns.intersection(price_panel.columns)

    for hold in periods:
        if hold <= 0:
            ic_values.append(0.0)
            continue

        forward_returns = price_panel.loc[
            common_dates, common_symbols
        ].pct_change(hold).shift(-hold)

        factor_values = factor_panel.loc[common_dates, common_symbols]
        aligned_returns = forward_returns.loc[common_dates, common_symbols]
        valid_count = (~(factor_values.isna() | aligned_returns.isna())).sum(axis=1)
        correlations = _row_spearman(factor_values, aligned_returns)
        ic_series = correlations.where(valid_count >= 5).dropna()
        mean_ic = float(ic_series.mean()) if not ic_series.empty else 0.0
        ic_values.append(round(mean_ic, 6))

    peak_idx = int(np.argmax(np.abs(ic_values)))
    peak_ic = ic_values[peak_idx]
    peak_period = periods[peak_idx]

    half_life = _find_half_life(periods, ic_values, peak_ic)

    return DecayAnalysis(
        factor_name=factor_name,
        periods=periods,
        ic_values=ic_values,
        peak_ic=peak_ic,
        peak_period=peak_period,
        half_life_days=half_life,
    )


def _find_half_life(
    periods: list[int], ic_values: list[float], peak_ic: float
) -> int | None:
    """Find the holding period where IC drops to 50% of its peak."""
    if abs(peak_ic) < 1e-8:
        return None

    half_ic = peak_ic / 2.0

    for i, ic in enumerate(ic_values):
        if abs(ic) <= abs(half_ic):
            if i == 0:
                return periods[0]
            prev_ic = ic_values[i - 1]
            prev_p = periods[i - 1]
            curr_p = periods[i]
            if abs(prev_ic - ic) < 1e-8:
                return curr_p
            ratio = abs(half_ic - ic) / abs(prev_ic - ic)
            return int(prev_p + ratio * (curr_p - prev_p))

    return None
