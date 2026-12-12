"""Purged K-Fold Cross-Validation for Factor Overfitting Detection.

Implements Combinatorial Purged K-Fold (CPCV) and standard Purged K-Fold
as described in Marcos Lopez de Prado "Advances in Financial Machine Learning"
to prevent data leakage and overfitting in time-series factor evaluation.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.backtest.performance import PerformanceEngine


def _normal_cdf(value: float) -> float:
    """Standard normal CDF, importing scipy on first use.

    ``scipy.stats`` costs ~2.5 s to import and this is its only use here, so
    keeping it at module level made every caller of this module pay for it.
    """
    from scipy import stats

    return float(stats.norm.cdf(value))


@dataclass
class PurgedKFoldResult:
    """Result of purged k-fold cross-validation."""
    n_splits: int
    n_samples: int
    embargo_pct: float
    purge_pct: float

    # Per-fold metrics
    fold_scores: list[dict[str, float]]
    fold_ic_mean: list[float]
    fold_ic_std: list[float]
    fold_icir: list[float]

    # Aggregate metrics
    mean_ic: float
    std_ic: float
    mean_icir: float
    std_icir: float

    # Overfitting indicators
    prob_overfit: float
    deflated_sharpe: float
    sharpe_ratio: float

    # CPCV specific
    combinatorial_scores: list[float] | None = None
    cpcv_mean: float | None = None
    cpcv_std: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_splits": self.n_splits,
            "n_samples": self.n_samples,
            "embargo_pct": self.embargo_pct,
            "purge_pct": self.purge_pct,
            "fold_scores": self.fold_scores,
            "fold_ic_mean": self.fold_ic_mean,
            "fold_ic_std": self.fold_ic_std,
            "fold_icir": self.fold_icir,
            "mean_ic": self.mean_ic,
            "std_ic": self.std_ic,
            "mean_icir": self.mean_icir,
            "std_icir": self.std_icir,
            "prob_overfit": self.prob_overfit,
            "deflated_sharpe": self.deflated_sharpe,
            "sharpe_ratio": self.sharpe_ratio,
            "combinatorial_scores": self.combinatorial_scores,
            "cpcv_mean": self.cpcv_mean,
            "cpcv_std": self.cpcv_std,
        }


def get_purged_kfold_indices(
    n_samples: int,
    n_splits: int = 5,
    embargo_pct: float = 0.01,
    purge_pct: float = 0.01,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Generate purged k-fold train/test indices for time-series data.

    Purging removes observations near the test set boundary to prevent leakage.
    Embargo adds a gap after the test set.

    Parameters
    ----------
    n_samples : int
        Total number of samples (time points)
    n_splits : int
        Number of folds
    embargo_pct : float
        Embargo as percentage of total samples (gap after test set)
    purge_pct : float
        Purge as percentage of total samples (remove near boundary)

    Returns
    -------
    List of (train_indices, test_indices) tuples
    """
    indices = np.arange(n_samples)
    split_size = n_samples // n_splits
    embargo = int(n_samples * embargo_pct)
    purge = int(n_samples * purge_pct)

    folds = []
    for i in range(n_splits):
        test_start = i * split_size
        test_end = min((i + 1) * split_size, n_samples)

        test_indices = indices[test_start:test_end]

        # Purge: remove purge samples before the test set and
        # max(purge, embargo) after it. Previously ``purge_end`` was
        # computed but unused, so a purge larger than the embargo leaked
        # post-test observations into the training set.
        purge_start = max(0, test_start - purge)
        embargo_end = min(n_samples, test_end + max(purge, embargo))

        # Train = everything except purged + embargo regions
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[purge_start:embargo_end] = False
        train_indices = indices[train_mask]

        if len(train_indices) > 0 and len(test_indices) > 0:
            folds.append((train_indices, test_indices))

    return folds


def get_combinatorial_purged_kfold_indices(
    n_samples: int,
    n_splits: int = 5,
    n_test_splits: int = 2,
    embargo_pct: float = 0.01,
    purge_pct: float = 0.01,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Generate Combinatorial Purged K-Fold (CPCV) indices.

    Creates all combinations of n_test_splits test folds from n_splits,
    applying purging and embargo to each combination.

    This is the gold standard for factor evaluation to prevent overfitting.

    Parameters
    ----------
    n_samples : int
        Total number of samples
    n_splits : int
        Total number of folds (e.g., 10)
    n_test_splits : int
        Number of folds to use as test set in each combination (e.g., 2)
    embargo_pct : float
        Embargo percentage
    purge_pct : float
        Purge percentage

    Returns
    -------
    List of (train_indices, test_indices) tuples for each combination
    """
    from itertools import combinations

    # First get standard purged folds
    base_folds = get_purged_kfold_indices(
        n_samples, n_splits, embargo_pct, purge_pct
    )

    if len(base_folds) != n_splits:
        warnings.warn(f"Could only create {len(base_folds)} base folds, expected {n_splits}", stacklevel=2)

    # Generate all combinations of test folds
    fold_indices = list(range(len(base_folds)))
    test_combinations = list(combinations(fold_indices, n_test_splits))

    combinatorial_folds = []
    for test_combo in test_combinations:
        # Test = union of selected folds
        test_indices = np.concatenate([base_folds[i][1] for i in test_combo])

        # Train = union of remaining folds (already purged)
        train_folds = [i for i in range(len(base_folds)) if i not in test_combo]
        train_indices = np.concatenate([base_folds[i][0] for i in train_folds])

        # Apply additional purging at combination boundaries
        train_indices = np.unique(train_indices)
        test_indices = np.unique(test_indices)

        if len(train_indices) > 0 and len(test_indices) > 0:
            combinatorial_folds.append((train_indices, test_indices))

    return combinatorial_folds


def _score_cv_folds(
    folds,
    common_dates,
    factor,
    returns,
    scoring_fn,
) -> tuple[list[dict[str, float]], list[float], list[float], list[float]]:
    fold_scores = []
    fold_ic_mean = []
    fold_ic_std = []
    fold_icir = []
    for _train_idx, test_idx in folds:
        test_dates = common_dates[test_idx]
        scores = scoring_fn(factor.loc[test_dates], returns.loc[test_dates])
        fold_scores.append(scores)
        fold_ic_mean.append(scores.get("ic_mean", 0.0))
        fold_ic_std.append(scores.get("ic_std", 0.0))
        fold_icir.append(scores.get("icir", 0.0))
    return fold_scores, fold_ic_mean, fold_ic_std, fold_icir


def _aggregate_cv_metrics(
    fold_ic_mean: list[float], fold_icir: list[float], n_trials: int
) -> dict[str, float]:
    mean_ic = float(np.mean(fold_ic_mean))
    std_ic = float(np.std(fold_ic_mean, ddof=1)) if len(fold_ic_mean) > 1 else 0.0
    mean_icir = float(np.mean(fold_icir))
    std_icir = float(np.std(fold_icir, ddof=1)) if len(fold_icir) > 1 else 0.0
    sharpe_ratio = PerformanceEngine.sharpe_from_returns(fold_ic_mean, ddof=1)
    deflated_sharpe = (
        sharpe_ratio
        * (1 - np.sqrt(2 / np.pi) * np.log(n_trials) / sharpe_ratio)
        if sharpe_ratio > 0
        else 0.0
    )
    if len(fold_icir) > 1 and std_icir > 0:
        z_score = mean_icir / std_icir / np.sqrt(n_trials)
        prob_overfit = _normal_cdf(-abs(z_score))
    else:
        prob_overfit = 0.5
    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "mean_icir": mean_icir,
        "std_icir": std_icir,
        "prob_overfit": prob_overfit,
        "deflated_sharpe": deflated_sharpe,
        "sharpe_ratio": sharpe_ratio,
    }


def run_purged_kfold_cv(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    scoring_fn: Callable[[pd.DataFrame, pd.DataFrame], dict[str, float]],
    n_splits: int = 5,
    embargo_pct: float = 0.01,
    purge_pct: float = 0.01,
) -> PurgedKFoldResult:
    """
    Run Purged K-Fold cross-validation for a factor.

    Parameters
    ----------
    factor_panel : pd.DataFrame
        Factor values (dates x assets)
    forward_returns : pd.DataFrame
        Forward returns (dates x assets)
    scoring_fn : Callable
        Function that takes (factor_subset, returns_subset) and returns metrics dict
        Expected keys: ic_mean, ic_std, icir (at minimum)
    n_splits : int
        Number of folds
    embargo_pct : float
        Embargo percentage
    purge_pct : float
        Purge percentage

    Returns
    -------
    PurgedKFoldResult with all metrics and overfitting indicators
    """
    # Align panels
    common_dates = factor_panel.index.intersection(forward_returns.index)
    common_assets = factor_panel.columns.intersection(forward_returns.columns)

    factor = factor_panel.loc[common_dates, common_assets]
    returns = forward_returns.loc[common_dates, common_assets]

    n_samples = len(common_dates)

    # Get purged fold indices
    folds = get_purged_kfold_indices(
        n_samples, n_splits, embargo_pct, purge_pct
    )

    fold_scores, fold_ic_mean, fold_ic_std, fold_icir = _score_cv_folds(
        folds, common_dates, factor, returns, scoring_fn
    )
    aggregated = _aggregate_cv_metrics(fold_ic_mean, fold_icir, n_splits)

    return PurgedKFoldResult(
        n_splits=n_splits,
        n_samples=n_samples,
        embargo_pct=embargo_pct,
        purge_pct=purge_pct,
        fold_scores=fold_scores,
        fold_ic_mean=fold_ic_mean,
        fold_ic_std=fold_ic_std,
        fold_icir=fold_icir,
        **aggregated,
    )


def run_combinatorial_purged_cv(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    scoring_fn: Callable[[pd.DataFrame, pd.DataFrame], dict[str, float]],
    n_splits: int = 10,
    n_test_splits: int = 2,
    embargo_pct: float = 0.01,
    purge_pct: float = 0.01,
) -> PurgedKFoldResult:
    """
    Run Combinatorial Purged K-Fold (CPCV) cross-validation.

    This is the most rigorous form of CV for time-series factors,
    creating all combinations of test folds to get a distribution
    of out-of-sample performance.

    Parameters
    ----------
    factor_panel : pd.DataFrame
        Factor values (dates x assets)
    forward_returns : pd.DataFrame
        Forward returns (dates x assets)
    scoring_fn : Callable
        Scoring function
    n_splits : int
        Total number of folds (e.g., 10)
    n_test_splits : int
        Number of folds per test combination (e.g., 2)
    embargo_pct : float
        Embargo percentage
    purge_pct : float
        Purge percentage

    Returns
    -------
    PurgedKFoldResult with combinatorial scores
    """
    # Align panels
    common_dates = factor_panel.index.intersection(forward_returns.index)
    common_assets = factor_panel.columns.intersection(forward_returns.columns)

    factor = factor_panel.loc[common_dates, common_assets]
    returns = forward_returns.loc[common_dates, common_assets]

    n_samples = len(common_dates)

    # Get CPCV fold indices
    folds = get_combinatorial_purged_kfold_indices(
        n_samples, n_splits, n_test_splits, embargo_pct, purge_pct
    )

    if not folds:
        raise ValueError("Could not generate valid CPCV folds")

    fold_scores, fold_ic_mean, fold_ic_std, fold_icir = _score_cv_folds(
        folds, common_dates, factor, returns, scoring_fn
    )
    aggregated = _aggregate_cv_metrics(fold_ic_mean, fold_icir, len(folds))

    return PurgedKFoldResult(
        n_splits=len(folds),
        n_samples=n_samples,
        embargo_pct=embargo_pct,
        purge_pct=purge_pct,
        fold_scores=fold_scores,
        fold_ic_mean=fold_ic_mean,
        fold_ic_std=fold_ic_std,
        fold_icir=fold_icir,
        **aggregated,
        combinatorial_scores=fold_icir,
        cpcv_mean=aggregated["mean_icir"],
        cpcv_std=aggregated["std_icir"],
    )


#: A date only contributes an IC when at least this many assets are usable.
_MIN_IC_ASSETS = 10


def scoring_fn_ic(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    include_details: bool = False,
) -> dict[str, float]:
    """Default scoring function: IC, IC_STD, ICIR.

    Spearman IC per date is just Pearson on within-date ranks, so the whole
    panel is ranked once instead of walking ``loc``/``dropna``/``reindex``/
    ``intersection``/``corr`` per date.  That per-date chain dominated GP v2
    mining (measured 8.4 s of a 23.9 s run, ~17k pandas ``dropna`` calls);
    this version produces the same numbers.
    """
    def build_result(
        ic_mean: float = 0.0,
        ic_std: float = 0.0,
        icir: float = 0.0,
        n_periods: int = 0,
    ) -> dict[str, float]:
        result = {"ic_mean": ic_mean, "ic_std": ic_std, "icir": icir}
        if include_details:
            t_stat = (
                icir * float(np.sqrt(n_periods))
                if ic_std > 0 and n_periods > 0
                else 0.0
            )
            result.update(t_stat=t_stat, n_periods=n_periods)
        return result

    dates = factor.index.intersection(returns.index)
    assets = factor.columns.intersection(returns.columns)
    if len(dates) == 0 or len(assets) == 0:
        return build_result()

    fv = factor.loc[dates, assets].to_numpy(dtype=float, na_value=np.nan)
    rv = returns.loc[dates, assets].to_numpy(dtype=float, na_value=np.nan)

    # Cross-sectional IC per date uses assets present in both panels.
    valid = ~np.isnan(fv) & ~np.isnan(rv)
    counts = valid.sum(axis=1)
    usable = counts > _MIN_IC_ASSETS
    if not usable.any():
        return build_result()

    masked_f = np.where(valid, fv, np.nan)
    masked_r = np.where(valid, rv, np.nan)
    # method="average" is scipy's rankdata default, i.e. what pandas'
    # spearman correlation uses for ties.
    f_rank = pd.DataFrame(masked_f).rank(axis=1, method="average").to_numpy()
    r_rank = pd.DataFrame(masked_r).rank(axis=1, method="average").to_numpy()
    f_rank = np.nan_to_num(f_rank, nan=0.0)
    r_rank = np.nan_to_num(r_rank, nan=0.0)

    safe_counts = np.where(counts > 0, counts, 1)
    f_centered = np.where(valid, f_rank - (f_rank.sum(axis=1) / safe_counts)[:, None], 0.0)
    r_centered = np.where(valid, r_rank - (r_rank.sum(axis=1) / safe_counts)[:, None], 0.0)

    covariance = (f_centered * r_centered).sum(axis=1)
    variance_f = (f_centered ** 2).sum(axis=1)
    variance_r = (r_centered ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        denominator = np.sqrt(variance_f * variance_r)
        ic = np.divide(covariance, denominator,
                       out=np.full_like(covariance, np.nan),
                       where=denominator > 0)

    ics = ic[usable & ~np.isnan(ic)]
    if ics.size == 0:
        return build_result()

    ic_mean = float(np.mean(ics))
    ic_std = float(np.std(ics, ddof=1))
    icir = ic_mean / ic_std if ic_std > 0 else 0.0

    return build_result(ic_mean, ic_std, icir, int(ics.size))


# Convenience function for direct use
def evaluate_factor_purged_cv(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    n_splits: int = 5,
    embargo_pct: float = 0.01,
    purge_pct: float = 0.01,
    combinatorial: bool = False,
    n_test_splits: int = 2,
) -> PurgedKFoldResult:
    """
    Evaluate a factor using Purged K-Fold or CPCV.

    Parameters
    ----------
    factor_panel : pd.DataFrame
        Factor values (dates x assets)
    forward_returns : pd.DataFrame
        Forward returns (dates x assets)
    n_splits : int
        Number of folds
    embargo_pct : float
        Embargo percentage
    purge_pct : float
        Purge percentage
    combinatorial : bool
        If True, run CPCV; else standard purged K-Fold
    n_test_splits : int
        For CPCV: number of test splits per combination

    Returns
    -------
    PurgedKFoldResult
    """
    if combinatorial:
        return run_combinatorial_purged_cv(
            factor_panel, forward_returns, scoring_fn_ic,
            n_splits, n_test_splits, embargo_pct, purge_pct
        )
    return run_purged_kfold_cv(
        factor_panel, forward_returns, scoring_fn_ic,
        n_splits, embargo_pct, purge_pct
    )
