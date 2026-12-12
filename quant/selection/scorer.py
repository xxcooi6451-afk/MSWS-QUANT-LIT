"""Factor Scoring Module.

Provides various methods for factor scoring and combination:
  - EqualWeightScorer: Equal weight combination
  - ICWeightedScorer: IC-weighted combination
  - RiskParityScorer: Risk parity weighting
  - RegressionScorer: Regression-based weights
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class FactorScorer(ABC):
    """Abstract base class for factor scoring."""

    @abstractmethod
    def score(
        self, factors: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        """Score factors and combine into composite scores."""


class EqualWeightScorer(FactorScorer):
    """Equal weight scoring."""

    def score(
        self, factors: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        if not factors:
            return {}

        df = pd.DataFrame(factors)
        # Rank each factor
        ranked = df.rank(axis=0, pct=True)
        # Equal weight average
        composite = ranked.mean(axis=1)
        return {"composite": composite.to_dict()}


class ICWeightedScorer(FactorScorer):
    """IC-weighted scoring."""

    def __init__(self, ic_values: dict[str, float] | None = None):
        self.ic_values = ic_values or {}

    def score(
        self, factors: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        if not factors:
            return {}

        df = pd.DataFrame(factors)
        ranked = df.rank(axis=0, pct=True)

        # Get weights from IC values
        weights = {}
        for col in df.columns:
            weights[col] = abs(self.ic_values.get(col, 1.0))

        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        # Weighted average
        composite = sum(
            ranked[col] * w for col, w in weights.items() if col in ranked.columns
        )
        return {"composite": composite.to_dict()}


class RiskParityScorer(FactorScorer):
    """Risk parity scoring (equal risk contribution)."""

    def score(
        self, factors: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        if not factors:
            return {}

        df = pd.DataFrame(factors)
        ranked = df.rank(axis=0, pct=True)

        # Compute covariance of ranked factors
        cov = ranked.cov()

        # Risk parity weights: w_i proportional to 1 / sqrt(diag(cov))
        diag = np.diag(cov.values)
        diag = np.maximum(diag, 1e-8)
        inv_vol = 1.0 / np.sqrt(diag)
        weights = inv_vol / inv_vol.sum()

        composite = sum(
            ranked[col] * w for col, w in zip(ranked.columns, weights, strict=False)
        )
        return {"composite": composite.to_dict()}


class RegressionScorer(FactorScorer):
    """Regression-based scoring (OLS on forward returns)."""

    def __init__(self, forward_returns: dict[str, dict[str, float]] | None = None):
        self.forward_returns = forward_returns or {}

    def score(
        self, factors: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        if not factors:
            return {}

        df = pd.DataFrame(factors)
        ranked = df.rank(axis=0, pct=True)

        # If we have forward returns, use regression to find weights
        if self.forward_returns:
            # Align data
            common_dates = set(df.index) & set(self.forward_returns.keys())
            if len(common_dates) < 20:
                return EqualWeightScorer().score(factors)

            # For each factor, regress forward returns on factor values
            weights = {}
            for col in df.columns:
                try:
                    x = df.loc[common_dates, col].values
                    y = np.array(
                        [
                            self.forward_returns[d].get("forward_return", 0)
                            for d in common_dates
                        ]
                    )
                    if len(x) > 10 and np.std(x) > 0:
                        # Simple regression coefficient
                        beta = np.cov(x, y)[0, 1] / np.var(x)
                        weights[col] = max(0, beta)
                    else:
                        weights[col] = 0
                except Exception:
                    weights[col] = 0

            total = sum(abs(w) for w in weights.values())
            if total > 0:
                weights = {k: max(v, 0) / total for k, v in weights.items()}
        else:
            # Equal weight if no forward returns
            weights = {col: 1.0 / len(df.columns) for col in df.columns}

        composite = sum(
            ranked[col] * w for col, w in weights.items() if col in ranked.columns
        )
        return {"composite": composite.to_dict()}


def create_scorer(method: str, **kwargs) -> FactorScorer:
    """Factory function to create scorer."""
    scorers = {
        "equal": EqualWeightScorer,
        "ic_weighted": ICWeightedScorer,
        "risk_parity": RiskParityScorer,
        "regression": RegressionScorer,
    }
    if method not in scorers:
        raise ValueError(
            f"Unknown weight method: {method}. Available: {list(scorers.keys())}"
        )
    return scorers[method](**kwargs)
