"""Fully vectorized factor metrics.

The original VectorizedEvaluator computes IC/decay/turnover with nested
Python loops over dates (and lags x dates for decay), which dominates
runtime. These helpers compute the same quantities with row-wise numpy /
pandas operations, replacing per-date Python loops with single array ops.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd


def _rank_rows(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Rank each row independently; NaN cells stay NaN."""
    return pd.DataFrame(a).rank(axis=1).to_numpy(dtype=float)


def _resolve_rank(
    values: npt.NDArray[np.float64],
    precomputed: npt.NDArray[np.float64] | None,
) -> npt.NDArray[np.float64]:
    """Reuse a precomputed rank panel, or compute it on demand."""
    return _rank_rows(values) if precomputed is None else precomputed


def rowwise_corr(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], min_periods: int = 2) -> npt.NDArray[np.float64]:
    """Row-wise Pearson correlation with pairwise NaN masking.

    Returns an array of length ``a.shape[0]``; rows with fewer than
    ``min_periods`` valid pairs or zero variance yield NaN.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    n = mask.sum(axis=1)

    # Use masked sums + counts instead of np.nanmean: nanmean emits
    # "Mean of empty slice" RuntimeWarnings for all-NaN rows (thousands of
    # them on sparse panels) and is slower.
    a2 = np.where(mask, a, 0.0)
    b2 = np.where(mask, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.where(n > 0, n, 1)
        ma = a2.sum(axis=1) / denom
        mb = b2.sum(axis=1) / denom

    da = np.where(mask, a - ma[:, None], 0.0)
    db = np.where(mask, b - mb[:, None], 0.0)

    num = (da * db).sum(axis=1)
    den = np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))

    with np.errstate(invalid="ignore", divide="ignore"):
        corr = num / den
    corr[(n < min_periods) | (~np.isfinite(corr))] = np.nan
    return corr


def rank_ic_series(
    factor_values: npt.NDArray[np.float64],
    returns_values: npt.NDArray[np.float64],
    min_periods: int = 20,
    *,
    factor_rank: npt.NDArray[np.float64] | None = None,
    returns_rank: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Per-date Spearman rank IC between factor and forward returns.

    Optional rank panels let a batch evaluator share the returns rank and
    reuse each factor rank across all of its metrics.
    """
    rf = _resolve_rank(factor_values, factor_rank)
    rr = _resolve_rank(returns_values, returns_rank)
    return rowwise_corr(rf, rr, min_periods=min_periods)


def pearson_ic_series(
    factor_values: npt.NDArray[np.float64],
    returns_values: npt.NDArray[np.float64],
    min_periods: int = 20,
) -> npt.NDArray[np.float64]:
    return rowwise_corr(factor_values, returns_values, min_periods=min_periods)


def _ic_series(
    factor_values: npt.NDArray[np.float64],
    returns_values: npt.NDArray[np.float64],
    method: str,
    min_periods: int,
    factor_rank: npt.NDArray[np.float64] | None = None,
    returns_rank: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    if method == "spearman":
        return rank_ic_series(
            factor_values,
            returns_values,
            min_periods,
            factor_rank=factor_rank,
            returns_rank=returns_rank,
        )
    return pearson_ic_series(factor_values, returns_values, min_periods)


def compute_icir(
    factor_values: npt.NDArray[np.float64],
    returns_values: npt.NDArray[np.float64],
    min_periods: int = 20,
    method: str = "spearman",
    *,
    factor_rank: npt.NDArray[np.float64] | None = None,
    returns_rank: npt.NDArray[np.float64] | None = None,
) -> float:
    ics = _ic_series(
        factor_values,
        returns_values,
        method,
        min_periods,
        factor_rank=factor_rank,
        returns_rank=returns_rank,
    )
    valid = ics[~np.isnan(ics)]
    if len(valid) < min_periods:
        return 0.0
    sd = float(np.std(valid))
    if sd == 0.0:
        return 0.0
    return float(np.mean(valid) / sd)


def compute_stability(
    factor_values: npt.NDArray[np.float64],
    returns_values: npt.NDArray[np.float64],
    min_periods: int = 20,
    method: str = "spearman",
    *,
    factor_rank: npt.NDArray[np.float64] | None = None,
    returns_rank: npt.NDArray[np.float64] | None = None,
) -> float:
    ics = _ic_series(
        factor_values,
        returns_values,
        method,
        min_periods,
        factor_rank=factor_rank,
        returns_rank=returns_rank,
    )
    valid = ics[~np.isnan(ics)]
    if len(valid) < min_periods:
        return 0.0

    mean_ic = float(np.mean(valid))
    if mean_ic > 0:
        sign_consistency = float(np.mean(valid > 0))
    else:
        sign_consistency = float(np.mean(valid < 0))

    if len(valid) > 1:
        ac = np.corrcoef(valid[:-1], valid[1:])[0, 1]
        autocorr = 0.0 if np.isnan(ac) else float(ac)
    else:
        autocorr = 0.0

    window = min(60, len(valid))
    if window >= 10:
        rs = pd.Series(valid).rolling(window, min_periods=10).std().mean()
        stability_score = 0.0 if np.isnan(rs) else float(1.0 / (1.0 + rs))
    else:
        stability_score = 0.0

    return float(0.4 * sign_consistency + 0.3 * max(0.0, autocorr) + 0.3 * stability_score)


def compute_decay(
    factor_values: npt.NDArray[np.float64],
    returns_values: npt.NDArray[np.float64],
    min_periods: int = 10,
    method: str = "spearman",
    max_lag: int = 60,
    *,
    factor_rank: npt.NDArray[np.float64] | None = None,
    returns_rank: npt.NDArray[np.float64] | None = None,
) -> float:
    """Decay AUC using one vectorized IC pass per lag (not per lag-day)."""
    n_dates = factor_values.shape[0]
    max_lag = min(max_lag, n_dates - 1)
    if max_lag < 1:
        return 0.0

    # Rank once, reuse across lags (avoids re-ranking the same rows 60x).
    if method == "spearman":
        rf = _resolve_rank(factor_values, factor_rank)
        rr = _resolve_rank(returns_values, returns_rank)
    else:
        rf = np.asarray(factor_values, dtype=float)
        rr = np.asarray(returns_values, dtype=float)

    lag_ics = []
    for lag in range(1, max_lag + 1):
        ics = rowwise_corr(rf[:-lag], rr[lag:], min_periods=min_periods)
        valid = ics[~np.isnan(ics)]
        lag_ics.append(float(np.mean(valid)) if len(valid) >= min_periods else 0.0)

    if not lag_ics or lag_ics[0] == 0.0:
        return 0.0

    arr: npt.NDArray[np.float64] = np.asarray(lag_ics, dtype=float)
    normalized = np.clip(arr / arr[0], 0.0, 1.0)
    return float(np.trapezoid(normalized) / len(normalized))


def compute_turnover(
    factor_values: npt.NDArray[np.float64],
    min_periods: int = 10,
    *,
    factor_rank: npt.NDArray[np.float64] | None = None,
) -> float:
    """Mean 1 - rank correlation between consecutive dates (vectorized)."""
    if factor_values.shape[0] < 2:
        return 1.0
    rf = _resolve_rank(factor_values, factor_rank)
    corr = rowwise_corr(rf[:-1], rf[1:], min_periods=min_periods)
    valid = corr[~np.isnan(corr)]
    if len(valid) == 0:
        return 1.0
    return float(np.mean(1.0 - valid))


def rank_ic_series_panel(
    factor_values: npt.NDArray[np.float64],
    returns_values: npt.NDArray[np.float64],
    min_periods: int = 10,
) -> npt.NDArray[np.float64]:
    """Compatibility entry point for panel-level GP search evaluation."""
    factor_values = np.asarray(factor_values, dtype=float)
    returns_values = np.asarray(returns_values, dtype=float)
    if factor_values.shape != returns_values.shape:
        raise ValueError("factor_values and returns_values must have the same shape")
    if factor_values.ndim != 2:
        raise ValueError("Input arrays must be 2D (n_dates, n_assets)")
    return rank_ic_series(
        factor_values,
        returns_values,
        min_periods=min_periods,
    )


__all__ = [
    "rowwise_corr",
    "rank_ic_series",
    "rank_ic_series_panel",
    "pearson_ic_series",
    "compute_icir",
    "compute_stability",
    "compute_decay",
    "compute_turnover",
]
