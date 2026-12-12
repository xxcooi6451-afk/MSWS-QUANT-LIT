""""Factor Autocorrelation Analysis.

Reference: alphalens.tears.create_autocorrelation_tear_sheet
         Qlib factor autocorrelation analysis

Provides:
- Factor autocorrelation across lags
- Turnover analysis (factor stability)
- Rank autocorrelation (Spearman)
- Mean reversion / momentum detection
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class AutocorrelationResult:
    """Factor autocorrelation analysis result."""

    factor_name: str
    lags: list[int]
    autocorrelations: list[float]
    rank_autocorrelations: list[float]
    p_values: list[float]
    is_significant: list[bool]
    half_life_lag: int | None
    mean_reversion_score: float
    stability_score: float


def compute_factor_autocorrelation(
    factor_panel: pd.DataFrame,
    max_lag: int = 20,
    method: str = "both",
) -> AutocorrelationResult:
    if factor_panel.empty:
        return AutocorrelationResult(
            factor_name="",
            lags=[],
            autocorrelations=[],
            rank_autocorrelations=[],
            p_values=[],
            is_significant=[],
            half_life_lag=None,
            mean_reversion_score=0.0,
            stability_score=0.0,
        )

    lags = list(range(1, min(max_lag, len(factor_panel) - 1) + 1))
    autocorrs = []
    rank_autocorrs = []
    p_values = []
    is_significant = []

    factor_values = factor_panel.values

    for lag in lags:
        current = factor_values[:-lag]
        lagged = factor_values[lag:]

        valid_mask = ~(np.isnan(current) | np.isnan(lagged))
        valid_count = valid_mask.sum(axis=1)

        period_autocorrs = []
        period_rank_autocorrs = []
        period_p_values = []

        for i in range(len(current)):
            if valid_count[i] < 3:
                period_autocorrs.append(np.nan)
                period_rank_autocorrs.append(np.nan)
                period_p_values.append(1.0)
                continue

            curr_valid = current[i][valid_mask[i]]
            lag_valid = lagged[i][valid_mask[i]]

            if method in ("pearson", "both"):
                try:
                    corr, p_val = stats.pearsonr(curr_valid, lag_valid)
                    period_autocorrs.append(float(corr))
                    period_p_values.append(float(p_val))
                except Exception:
                    period_autocorrs.append(np.nan)
                    period_p_values.append(1.0)

            if method in ("spearman", "both"):
                try:
                    rank_curr = stats.rankdata(curr_valid)
                    rank_lag = stats.rankdata(lag_valid)
                    rank_corr, _ = stats.pearsonr(rank_curr, rank_lag)
                    period_rank_autocorrs.append(float(rank_corr))
                except Exception:
                    period_rank_autocorrs.append(np.nan)

        mean_autocorr = float(np.nanmean(period_autocorrs)) if period_autocorrs else 0.0
        mean_rank_autocorr = float(np.nanmean(period_rank_autocorrs)) if period_rank_autocorrs else 0.0
        mean_p = float(np.nanmean(period_p_values)) if period_p_values else 1.0

        autocorrs.append(mean_autocorr)
        rank_autocorrs.append(mean_rank_autocorr)
        p_values.append(mean_p)
        is_significant.append(mean_p < 0.05)

    half_life = _estimate_half_life(lags, autocorrs)
    mean_rev_score = -autocorrs[0] if autocorrs else 0.0
    stability_score = 1.0 - min(abs(autocorrs[0]), 1.0) if autocorrs else 0.0

    return AutocorrelationResult(
        factor_name="",
        lags=lags,
        autocorrelations=[round(v, 6) for v in autocorrs],
        rank_autocorrelations=[round(v, 6) for v in rank_autocorrs],
        p_values=[round(v, 6) for v in p_values],
        is_significant=is_significant,
        half_life_lag=half_life,
        mean_reversion_score=round(mean_rev_score, 4),
        stability_score=round(stability_score, 4),
    )


def _estimate_half_life(lags: list[int], autocorrs: list[float]) -> int | None:
    if not autocorrs:
        return None
    initial = abs(autocorrs[0])
    if initial < 1e-10:
        return None
    target = initial / 2.0
    for lag, ac in zip(lags, autocorrs, strict=False):
        if abs(ac) <= target:
            return lag
    return None


def compute_turnover_analysis(
    factor_panel: pd.DataFrame,
    quantiles: int = 5,
) -> dict:
    if factor_panel.empty or len(factor_panel) < 2:
        return {
            "factor_turnover": {},
            "quantile_turnover": {},
            "mean_turnover": 0.0,
            "max_turnover": 0.0,
        }

    ranks = factor_panel.rank(axis=1, method="first")
    quantile_labels = ranks.apply(
        lambda x: pd.qcut(x.dropna(), quantiles, labels=False, duplicates="drop"),
        axis=1,
    )

    turnover_by_date = []
    quantile_turnover = {q: [] for q in range(quantiles)}

    dates = factor_panel.index
    for i in range(1, len(dates)):
        prev_q = quantile_labels.loc[dates[i-1]]
        curr_q = quantile_labels.loc[dates[i]]

        common_symbols = prev_q.index.intersection(curr_q.index)
        if len(common_symbols) == 0:
            continue

        prev_q = prev_q.loc[common_symbols]
        curr_q = curr_q.loc[common_symbols]

        changed = (prev_q != curr_q).sum()
        total = len(common_symbols)
        turnover_by_date.append(changed / total if total > 0 else 0)

        for q in range(quantiles):
            prev_in_q = prev_q[prev_q == q].index
            curr_in_q = curr_q[curr_q == q].index
            if len(prev_in_q) > 0:
                q_changed = len(set(prev_in_q).symmetric_difference(set(curr_in_q)))
                quantile_turnover[q].append(q_changed / len(prev_in_q))

    factor_turnover = dict(zip(dates[1:].astype(str), turnover_by_date, strict=False))

    mean_q_turnover = {}
    for q in range(quantiles):
        vals = quantile_turnover[q]
        mean_q_turnover[q] = float(np.mean(vals)) if vals else 0.0

    return {
        "factor_turnover": factor_turnover,
        "quantile_turnover": mean_q_turnover,
        "mean_turnover": float(np.mean(turnover_by_date)) if turnover_by_date else 0.0,
        "max_turnover": float(np.max(turnover_by_date)) if turnover_by_date else 0.0,
    }


def compute_rank_autocorrelation(
    factor_panel: pd.DataFrame,
    max_lag: int = 20,
) -> dict:
    result = compute_factor_autocorrelation(factor_panel, max_lag, method="spearman")
    return {
        "lags": result.lags,
        "autocorrelations": result.rank_autocorrelations,
        "half_life_lag": result.half_life_lag,
        "mean_rank_autocorr": float(np.mean(result.rank_autocorrelations)) if result.rank_autocorrelations else 0.0,
    }
