"""Deterministic correlation-aware feature selection for training folds."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


class CorrelationAwareSelector:
    """Select high-value, non-redundant features without deriving model weights.

    Call ``fit`` with one training fold only. Selection is deliberately separate
    from model fitting and composite construction so validation data cannot
    influence the chosen feature set.
    """

    def __init__(
        self,
        *,
        top_k: int = 20,
        correlation_threshold: float = 0.9,
        min_periods: int = 20,
        method: str = "spearman",
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0 < correlation_threshold <= 1:
            raise ValueError("correlation_threshold must be in (0, 1]")
        if min_periods < 2:
            raise ValueError("min_periods must be at least 2")
        self.top_k = int(top_k)
        self.correlation_threshold = float(correlation_threshold)
        self.min_periods = int(min_periods)
        self.method = method
        self.selected_: tuple[str, ...] = ()
        self.selection_report_ = pd.DataFrame()

    def fit(self, features: pd.DataFrame, importance: Mapping[str, float]) -> 'CorrelationAwareSelector':
        correlations = features.corr(
            method=self.method, min_periods=self.min_periods
        ).abs()
        ordered = sorted(
            features.columns,
            key=lambda name: (-float(importance.get(name, -np.inf)), str(name)),
        )
        selected: list[str] = []
        rows = []
        for name in ordered:
            value = float(importance.get(name, -np.inf))
            series = features[name]
            reason = ""
            correlated_with = ""
            max_correlation = 0.0
            if not np.isfinite(value):
                reason = "missing_importance"
            elif series.nunique(dropna=True) <= 1:
                reason = "constant_or_empty"
            else:
                if selected:
                    related = correlations.loc[name, selected]
                    if related.notna().any():
                        correlated_with = str(related.idxmax())
                        max_correlation = float(related.max())
                        if max_correlation >= self.correlation_threshold:
                            reason = "redundant"
                if not reason and len(selected) >= self.top_k:
                    reason = "outside_top_k"
                if not reason:
                    selected.append(name)
            rows.append({
                "feature": name,
                "importance": value,
                "selected": not reason,
                "reason": reason or "selected",
                "correlated_with": correlated_with,
                "max_abs_correlation": max_correlation,
            })
        self.selected_ = tuple(selected)
        self.selection_report_ = pd.DataFrame(rows).set_index("feature")
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        if not self.selected_:
            raise ValueError("selector has no selected features; call fit first")
        missing = set(self.selected_).difference(features.columns)
        if missing:
            raise ValueError(f"missing selected features: {sorted(missing)}")
        return features.loc[:, list(self.selected_)]

    def fit_transform(
        self, features: pd.DataFrame, importance: Mapping[str, float]
    ) -> pd.DataFrame:
        return self.fit(features, importance).transform(features)


__all__ = ["CorrelationAwareSelector"]
