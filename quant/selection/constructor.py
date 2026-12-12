"""Portfolio Constructor Module.

Provides various methods for portfolio construction from factor scores:
  - TopNConstructor: Top-N equal weight portfolio
  - WeightedConstructor: Score-weighted portfolio
  - RiskBudgetConstructor: Risk budgeting portfolio
  - SectorNeutralConstructor: Sector-neutral portfolio
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from quant.portfolio.optimizer import (
    OptimizationConfig,
    OptimizationResult,
    optimize_weights,
)


class PortfolioConstructor(ABC):
    """Abstract base class for portfolio construction."""

    @abstractmethod
    def build(self, scores: dict[str, float], **kwargs) -> dict[str, float]:
        """Build portfolio weights from scores."""


class TopNConstructor:
    """Top-N equal weight portfolio."""

    def __init__(self, top_n: int = 20, max_weight: float = 0.10,
                 min_weight: float = 0.0, long_only: bool = True):
        self.top_n = top_n
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.long_only = long_only

    def build(self, scores: dict[str, float], **kwargs) -> dict[str, float]:
        del kwargs
        if not scores:
            return {}

        series = pd.Series(scores)

        if self.long_only:
            series = series[series > 0]

        # Select top N
        top = series.nlargest(self.top_n)

        if len(top) == 0:
            return {}

        # Equal weight with caps
        weight = 1.0 / len(top)
        weight = min(weight, self.max_weight)
        weight = max(weight, self.min_weight)

        result = dict.fromkeys(top.index, weight)

        # Normalize to sum to 1
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}

        return result


class WeightedConstructor:
    """Score-weighted portfolio."""

    def __init__(self, max_weight: float = 0.10, min_weight: float = 0.0,
                 long_only: bool = True):
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.long_only = long_only

    def build(self, scores: dict[str, float], **kwargs) -> dict[str, float]:
        del kwargs
        if not scores:
            return {}

        series = pd.Series(scores)

        if self.long_only:
            series = series[series > series.median()]

        # Clip negative values
        series = series.clip(lower=0)

        # Normalize
        total = series.sum()
        if total <= 0:
            return {}

        weights = series / total
        weights = weights.clip(upper=self.max_weight)

        # Re-normalize after clipping
        total = weights.sum()
        if total > 0:
            weights = weights / total
            weights = weights.clip(upper=self.max_weight)

        return weights.to_dict()


class RiskBudgetConstructor:
    """Risk budgeting portfolio - equal risk contribution."""

    def __init__(self, max_weight: float = 0.20, min_weight: float = 0.0,
                 long_only: bool = True):
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.long_only = long_only

    def build(self, scores: dict[str, float],
              cov_matrix: pd.DataFrame | None = None,
              **kwargs) -> dict[str, float]:
        del kwargs
        if not scores:
            return {}

        series = pd.Series(scores)

        if self.long_only:
            series = series[series > series.median()]

        series = series.clip(lower=0)

        # Risk budgeting: equal risk contribution
        # w_i proportional to 1 / sqrt(diag(cov))
        if cov_matrix is not None and len(cov_matrix) > 0:
            # Align covariance with scores
            common = series.index.intersection(cov_matrix.index)
            if len(common) > 1:
                cov = cov_matrix.loc[common, common]
                series[common]

                # Risk budget weights: w_i = (1/sigma_i) / sum(1/sigma_j)
                diag = np.diag(cov.values)
                diag = np.maximum(diag, 1e-8)
                inv_vol = 1.0 / np.sqrt(diag)
                weights = inv_vol / inv_vol.sum()

                # Map back to all symbols
                result = dict.fromkeys(series.index, 0.0)
                for i, sym in enumerate(common):
                    result[sym] = weights[i]

                # Apply caps
                for k in result:
                    result[k] = min(max(result[k], self.min_weight), self.max_weight)

                total = sum(result.values())
                if total > 0:
                    result = {k: v / total for k, v in result.items()}
                return result

        # Fallback: inverse volatility
        n = len(series)
        weights = np.ones(n) / n

        result = {sym: weights[i] for i, sym in enumerate(series.index)}

        # Apply caps
        for k in result:
            result[k] = min(max(result[k], self.min_weight), self.max_weight)

        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}
        return result


class SectorNeutralConstructor:
    """Sector-neutral portfolio construction."""

    def __init__(self, sector_map: dict[str, str],
                 top_n: int = 20, max_weight: float = 0.10,
                 max_sector_weight: float = 0.30):
        self.sector_map = sector_map
        self.top_n = top_n
        self.max_weight = max_weight
        self.max_sector_weight = max_sector_weight

    def build(self, scores: dict[str, float], **kwargs) -> dict[str, float]:
        del kwargs
        if not scores:
            return {}

        series = pd.Series(scores)
        series = series[series > 0]  # Long only

        if len(series) == 0:
            return {}

        # Group by sector
        sector_scores = {}
        for sym, score in series.items():
            sector = self.sector_map.get(sym, "Unknown")
            if sector not in sector_scores:
                sector_scores[sector] = []
            sector_scores[sector].append((sym, score))

        # Select top N per sector
        selected = {}
        for stocks in sector_scores.values():
            stocks.sort(key=lambda x: x[1], reverse=True)
            selected.update(
                dict(stocks[:max(1, self.top_n // len(sector_scores))])
            )

        if not selected:
            return {}

        # Equal weight with sector cap
        n_selected = len(selected)
        weight = 1.0 / n_selected
        weight = min(weight, self.max_weight)

        # Check sector concentration
        sector_weights = {}
        for sym, w in selected.items():
            sector = self.sector_map.get(sym, "Unknown")
            sector_weights[sector] = sector_weights.get(sector, 0) + w

        # Reduce if any sector exceeds limit
        for sector, w in sector_weights.items():
            if w > self.max_sector_weight:
                scale = self.max_sector_weight / w
                for sym in selected:
                    if self.sector_map.get(sym) == sector:
                        selected[sym] *= scale

        # Normalize
        total = sum(selected.values())
        if total > 0:
            selected = {k: v / total for k, v in selected.items()}

         # Apply caps
        for k in selected:
            selected[k] = min(max(selected[k], 0), 0.10)

        total = sum(selected.values())
        if total > 0:
            selected = {k: v / total for k, v in selected.items()}
        return selected


class OptimizerConstructor:
    """Mean-variance optimizer plugged into the selection pipeline (plan 6.3).

    Wraps :func:`quant.portfolio.optimizer.optimize_weights` so factor composite
    scores can flow through the same ``constructor.build(scores, ...)`` contract
    as the simpler constructors. It selects the top-N names by score, then solves
    the constrained mean-variance problem over that subset.

    ``build`` requires a ``covariance`` frame; ``expected_returns`` defaults to
    the (top-N) composite scores when not supplied. The full
    :class:`OptimizationResult` is kept on ``last_result`` after every call.
    """

    def __init__(
        self,
        *,
        top_n: int = 30,
        risk_aversion: float = 2.0,
        max_weight: float = 0.10,
        min_weight: float = 0.0,
        long_only: bool = True,
        transaction_cost_bps: float = 10.0,
        turnover_limit: float | None = None,
        sector_caps: dict[str, float] | None = None,
        sector_map: dict[str, str] | None = None,
        style_exposures: dict[str, dict[str, float]] | None = None,
        style_limits: dict[str, float] | None = None,
    ):
        self.top_n = top_n
        self.config = OptimizationConfig(
            risk_aversion=risk_aversion,
            max_weight=max_weight,
            min_weight=min_weight,
            long_only=long_only,
            transaction_cost_bps=transaction_cost_bps,
            turnover_limit=turnover_limit,
            sector_caps=dict(sector_caps or {}),
            style_exposures={k: dict(v) for k, v in (style_exposures or {}).items()},
            style_limits=dict(style_limits or {}),
        )
        self.sector_map = dict(sector_map) if sector_map else None
        self.last_result: OptimizationResult | None = None

    def build(
        self,
        scores: dict[str, float],
        *,
        covariance: pd.DataFrame | None = None,
        expected_returns: dict[str, float] | None = None,
        current_weights: dict[str, float] | None = None,
        sector_map: dict[str, str] | None = None,
        **kwargs,
    ) -> dict[str, float]:
        del kwargs
        if not scores:
            return {}
        if covariance is None or len(covariance) == 0:
            raise ValueError("OptimizerConstructor requires a covariance matrix")

        series = pd.Series(scores)
        if self.config.long_only:
            series = series[series > 0]
        if series.empty:
            return {}
        top = series.nlargest(self.top_n)

        # Normalise the covariance index/columns to strings so symbol dtypes do
        # not have to match the score keys exactly.
        cov = covariance.copy()
        cov.index = [str(i) for i in cov.index]
        cov.columns = [str(c) for c in cov.columns]
        universe = [symbol for symbol in top.index.astype(str) if symbol in cov.index]
        if not universe:
            return {}
        sub_cov = cov.loc[universe, universe]

        if expected_returns is None:
            mu = {symbol: float(top[str(symbol)]) for symbol in universe}
        else:
            mu = {}
            for symbol in universe:
                if symbol not in expected_returns:
                    raise ValueError(
                        f"expected_returns missing symbol: {symbol}"
                    )
                mu[symbol] = float(expected_returns[symbol])

        result = optimize_weights(
            mu,
            sub_cov,
            config=self.config,
            current_weights=current_weights,
            sector_map=sector_map or self.sector_map,
        )
        self.last_result = result
        return result.weights


def create_constructor(method: str, **kwargs):
    """Factory function to create portfolio constructor."""
    constructors = {
        "top_n": TopNConstructor,
        "weighted": WeightedConstructor,
        "risk_budget": RiskBudgetConstructor,
        "sector_neutral": SectorNeutralConstructor,
        "optimizer": OptimizerConstructor,
    }
    if method not in constructors:
        raise ValueError(f"Unknown constructor method: {method}. Available: {list(constructors.keys())}")
    return constructors[method](**kwargs)
