"""Factor orthogonality / redundancy analysis.

Given a table of factor time series (or factor returns) indexed by date with one
column per factor, this module reports:
  - the factor correlation matrix and average absolute correlation
  - Variance Inflation Factors (VIF) for multicollinearity
  - PCA explained-variance ratios (how many independent directions exist)
  - highly-correlated (redundant) factor pairs
  - a recommended non-redundant subset (greedy min-correlation selection)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError


@dataclass
class OrthogonalityReport:
    """Result of a factor orthogonality check."""

    corr_matrix: pd.DataFrame
    vif: dict[str, float]
    pca_explained: list[float]
    redundant_pairs: list[tuple[str, str, float]]
    recommended: list[str]
    n_factors: int
    avg_abs_corr: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "n_factors": self.n_factors,
            "avg_abs_corr": self.avg_abs_corr,
            "max_vif": max(self.vif.values()) if self.vif else 0.0,
            "n_redundant_pairs": len(self.redundant_pairs),
            "n_recommended": len(self.recommended),
            "pca_pc1_explained": self.pca_explained[0] if self.pca_explained else 0.0,
        }


class OrthogonalityChecker:
    """Compute correlation, VIF, PCA and a non-redundant subset."""

    def __init__(
        self,
        factor_returns: pd.DataFrame,
        *,
        corr_threshold: float = 0.7,
        vif_threshold: float = 10.0,
    ):
        if not isinstance(factor_returns, pd.DataFrame):
            raise ConfigurationError("factor_returns must be a DataFrame (date x factor)")
        if factor_returns.shape[1] < 2:
            raise ConfigurationError("need at least 2 factors for an orthogonality check")
        self.factor_returns = factor_returns.dropna(how="any")
        if self.factor_returns.empty:
            raise ConfigurationError("factor_returns empty after dropping NaNs")
        self.corr_threshold = float(corr_threshold)
        self.vif_threshold = float(vif_threshold)

    # -- components ----------------------------------------------------------

    def correlation_matrix(self) -> pd.DataFrame:
        return self.factor_returns.corr()

    def vif_scores(self) -> dict[str, float]:
        cols = list(self.factor_returns.columns)
        X = self.factor_returns.to_numpy(dtype=float)
        out: dict[str, float] = {}
        for i, name in enumerate(cols):
            y = X[:, i]
            others = np.delete(X, i, axis=1)
            # Add intercept.
            design = np.column_stack([np.ones(len(y)), others])
            try:
                beta, *_ = np.linalg.lstsq(design, y, rcond=None)
                resid = y - design @ beta
                ss_res = float(np.sum(resid ** 2))
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                r2 = min(max(r2, 0.0), 1.0 - 1e-12)
                out[name] = 1.0 / (1.0 - r2)
            except Exception:
                out[name] = float("inf")
        return out

    def pca_explained(self) -> list[float]:
        X = self.factor_returns.to_numpy(dtype=float)
        X = X - X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        X = X / sd
        # Explained variance via SVD of the correlation-scaled matrix.
        try:
            _, s, _ = np.linalg.svd(X, full_matrices=False)
            var = (s ** 2) / max(len(X) - 1, 1)
            total = var.sum()
            return [float(v / total) for v in var] if total > 0 else []
        except Exception:
            return []

    def redundant_pairs(self) -> list[tuple[str, str, float]]:
        corr = self.correlation_matrix()
        cols = list(corr.columns)
        pairs: list[tuple[str, str, float]] = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                c = float(corr.iloc[i, j])
                if abs(c) >= self.corr_threshold:
                    pairs.append((cols[i], cols[j], c))
        pairs.sort(key=lambda t: -abs(t[2]))
        return pairs

    def recommend_subset(self) -> list[str]:
        """Greedy selection: keep factors with the lowest max-correlation to date."""
        corr = self.correlation_matrix()
        cols = list(corr.columns)
        remaining = set(cols)
        selected: list[str] = []
        while remaining:
            best, best_score = None, None
            for f in remaining:
                if not selected:
                    score = 0.0
                else:
                    score = max(abs(float(corr.loc[f, s])) for s in selected)
                if best_score is None or score < best_score:
                    best, best_score = f, score
            assert best is not None
            # Stop adding once the next factor would be too correlated.
            if selected and best_score is not None and best_score >= self.corr_threshold:
                break
            selected.append(best)
            remaining.discard(best)
        return selected

    def check(self) -> OrthogonalityReport:
        corr = self.correlation_matrix()
        n = len(corr.columns)
        if n > 1:
            tri = corr.where(~np.eye(n, dtype=bool))
            avg_abs = float(tri.abs().stack().mean())
        else:
            avg_abs = 0.0
        return OrthogonalityReport(
            corr_matrix=corr,
            vif=self.vif_scores(),
            pca_explained=self.pca_explained(),
            redundant_pairs=self.redundant_pairs(),
            recommended=self.recommend_subset(),
            n_factors=n,
            avg_abs_corr=avg_abs,
            metadata={
                "corr_threshold": self.corr_threshold,
                "vif_threshold": self.vif_threshold,
                "n_obs": len(self.factor_returns),
            },
        )


__all__ = ["OrthogonalityChecker", "OrthogonalityReport"]
