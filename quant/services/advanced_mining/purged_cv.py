"""Purged K-Fold Cross-Validation for Time Series (Lopez de Prado)."""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


class PurgedKFold:
    """Purged K-Fold cross-validation for time series (Lopez de Prado).

    Purges observations between train and test to avoid leakage.
    """

    def __init__(
        self,
        n_splits: int = 5,
        purge_ratio: float = 0.1,
        embargo_ratio: float = 0.01,
    ):
        self.n_splits = n_splits
        self.purge_ratio = purge_ratio
        self.embargo_ratio = embargo_ratio

    def split(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate train/test indices with purging and embargo.

        Args:
            X: Feature DataFrame (dates x symbols or just dates index).
            y: Optional target DataFrame.

        Yields:
            (train_indices, test_indices) for each fold.
        """
        del y
        n = len(X)
        indices = np.arange(n)
        fold_size = n // self.n_splits
        purge_size = int(fold_size * self.purge_ratio)
        embargo_size = int(n * self.embargo_ratio)

        for i in range(self.n_splits):
            test_start = i * fold_size
            test_end = min((i + 1) * fold_size, n)

            train_start = 0
            train_end = max(0, test_start - purge_size)
            train_indices_1 = indices[train_start:train_end]

            train_start_2 = test_end + purge_size
            train_indices_2 = indices[train_start_2:]

            train_indices = np.concatenate([train_indices_1, train_indices_2])
            test_indices = indices[test_start:test_end]

            if i < self.n_splits - 1:
                embargo_end = min(test_end + embargo_size, n)
                train_indices = train_indices[train_indices < test_start - purge_size]
                train_indices = np.concatenate([
                    train_indices[train_indices < test_start - purge_size],
                    train_indices[train_indices >= embargo_end]
                ])

            if len(train_indices) > 0 and len(test_indices) > 0:
                yield train_indices, test_indices


def purged_kfold_cv_score(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    n_splits: int = 5,
    purge_ratio: float = 0.1,
    embargo_ratio: float = 0.01,
    metric: str = "icir",  # "icir", "ic_mean", "composite"
) -> dict[str, Any]:
    """Evaluate factor using Purged K-Fold CV.

    Returns:
        Dictionary with mean, std, and per-fold scores.
    """
    pkf = PurgedKFold(n_splits=n_splits, purge_ratio=purge_ratio, embargo_ratio=embargo_ratio)
    scores: list[float] = []

    for train_idx, test_idx in pkf.split(factor_panel):
        train_factor = factor_panel.iloc[train_idx]
        test_factor = factor_panel.iloc[test_idx]
        forward_returns.iloc[train_idx]
        test_returns = forward_returns.iloc[test_idx]

        if len(train_factor) < 10 or len(test_factor) < 10:
            continue

        from quant.factors_zoo.evaluation import evaluate_factor_comprehensive
        ic_analysis = evaluate_factor_comprehensive(test_factor, test_returns)

        class CVDiagnostics:
            def __init__(self, ic_analysis: Any):
                self.composite_score = 0.0
                self.validation_icir = 0.0
                self.validation_ic_mean = 0.0
                if ic_analysis.results:
                    best = ic_analysis.results[0]
                    self.validation_icir = best.icir
                    self.validation_ic_mean = best.ic_mean
                    self.composite_score = min(100, max(0, abs(best.icir) * 50))
        diagnostics = CVDiagnostics(ic_analysis)

        if metric == "icir":
            score = abs(diagnostics.validation_icir)
        elif metric == "ic_mean":
            score = abs(diagnostics.validation_ic_mean)
        elif metric == "composite":
            score = diagnostics.composite_score
        else:
            score = abs(diagnostics.validation_icir)

        if not np.isnan(score) and np.isfinite(score):
            scores.append(score)

    if not scores:
        return {"mean": 0.0, "std": 0.0, "scores": [], "n_folds": 0}

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "scores": scores,
        "n_folds": len(scores),
    }
