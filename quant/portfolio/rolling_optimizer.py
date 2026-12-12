"""Multi-period rolling mean-variance rebalancing (plan 6.3).

Single-shot :func:`quant.portfolio.optimizer.optimize_weights` solves one
portfolio. Real mandates rebalance on a schedule instead, so this module walks a
return panel forward:

* at each rebalance date it re-estimates ``mu`` / ``cov`` on a **trailing**
  window (strictly before the rebalance date, so there is no lookahead);
* it solves the same constrained problem, charging the L1 transaction-cost term
  on the realised turnover from the previous target;
* it returns the full weight path plus per-rebalance turnover and cost, which a
  backtest can attribute as implementation cost.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from quant.portfolio.optimizer import (
    OptimizationConfig,
    OptimizationResult,
    optimize_weights,
)


@dataclass(frozen=True)
class RollingOptimizeConfig:
    """Schedule and estimation knobs for :func:`rolling_optimize`."""

    lookback: int = 60
    rebalance_every: int = 20
    min_observations: int = 20
    risk_aversion: float = 2.0
    max_weight: float = 0.25
    min_weight: float = 0.0
    long_only: bool = True
    transaction_cost_bps: float = 10.0
    turnover_limit: float | None = None
    sector_caps: Mapping[str, float] = field(default_factory=dict)
    annualization: int = 252


@dataclass
class RollingOptimizationResult:
    """Weight path and realised rebalancing costs."""

    weight_path: pd.DataFrame
    turnover: pd.Series
    transaction_cost: pd.Series
    statuses: list[str]
    total_turnover: float
    total_cost: float
    results: list[OptimizationResult] = field(default_factory=list)

    @property
    def n_rebalances(self) -> int:
        return len(self.weight_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rebalances": self.n_rebalances,
            "total_turnover": round(self.total_turnover, 6),
            "total_cost": round(self.total_cost, 6),
            "statuses": list(self.statuses),
            "weight_path": {
                (str(date) if not hasattr(date, "isoformat") else date.isoformat()): {
                    symbol: round(float(value), 6)
                    for symbol, value in row.items()
                }
                for date, row in self.weight_path.iterrows()
            },
            "turnover": {
                str(index): round(float(value), 6)
                for index, value in self.turnover.items()
            },
            "transaction_cost": {
                str(index): round(float(value), 6)
                for index, value in self.transaction_cost.items()
            },
        }


def _rebalance_positions(
    index: pd.Index,
    config: RollingOptimizeConfig,
    rebalance_dates: Sequence[Any] | None,
) -> list[int]:
    if rebalance_dates is not None:
        positions = [int(index.get_loc(date)) for date in rebalance_dates]
    else:
        positions = list(range(config.lookback, len(index), config.rebalance_every))
    return [pos for pos in positions if pos >= 0]


def _estimate_inputs(
    window: pd.DataFrame, annualization: int
) -> tuple[dict[str, float], pd.DataFrame]:
    mu = window.mean() * float(annualization)
    cov = window.cov() * float(annualization)
    return {str(s): float(v) for s, v in mu.items()}, cov


def rolling_optimize(
    returns: pd.DataFrame,
    *,
    config: RollingOptimizeConfig | None = None,
    sector_map: Mapping[str, str] | None = None,
    initial_weights: Mapping[str, float] | None = None,
    rebalance_dates: Sequence[Any] | None = None,
) -> RollingOptimizationResult:
    """Solve the constrained MV problem on a rolling rebalance schedule."""
    cfg = config or RollingOptimizeConfig()
    panel = returns.dropna(how="all")
    if panel.empty:
        raise ValueError("returns must contain at least one observation")
    if cfg.lookback < 2:
        raise ValueError("lookback must be at least 2")

    previous: dict[str, float] = dict(initial_weights or {})
    rows: dict[Any, dict[str, float]] = {}
    turnover: dict[Any, float] = {}
    costs: dict[Any, float] = {}
    statuses: list[str] = []
    results: list[OptimizationResult] = []
    cost_rate = max(float(cfg.transaction_cost_bps), 0.0) / 10_000.0

    for pos in _rebalance_positions(panel.index, cfg, rebalance_dates):
        window = panel.iloc[max(0, pos - cfg.lookback):pos].dropna()
        if len(window) < cfg.min_observations:
            continue
        mu, cov = _estimate_inputs(window, cfg.annualization)
        result = optimize_weights(
            mu,
            cov,
            config=OptimizationConfig(
                risk_aversion=cfg.risk_aversion,
                max_weight=cfg.max_weight,
                min_weight=cfg.min_weight,
                long_only=cfg.long_only,
                transaction_cost_bps=cfg.transaction_cost_bps,
                turnover_limit=cfg.turnover_limit,
                sector_caps=dict(cfg.sector_caps),
            ),
            current_weights=previous,
            sector_map=sector_map,
        )
        date = panel.index[pos]
        weights = {str(s): float(w) for s, w in result.weights.items()}
        realised = float(
            sum(
                abs(weights.get(symbol, 0.0) - float(previous.get(symbol, 0.0)))
                for symbol in set(weights) | set(previous)
            )
        )
        rows[date] = weights
        turnover[date] = realised
        costs[date] = realised * cost_rate
        statuses.append(result.status)
        results.append(result)
        previous = weights

    if not rows:
        raise ValueError(
            "no rebalance produced a solution; check lookback / min_observations"
        )

    weight_path = pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)
    turnover_series = pd.Series(turnover, dtype=float)
    cost_series = pd.Series(costs, dtype=float)
    return RollingOptimizationResult(
        weight_path=weight_path,
        turnover=turnover_series,
        transaction_cost=cost_series,
        statuses=statuses,
        total_turnover=float(turnover_series.sum()),
        total_cost=float(cost_series.sum()),
        results=results,
    )


__all__ = [
    "RollingOptimizeConfig",
    "RollingOptimizationResult",
    "rolling_optimize",
]
