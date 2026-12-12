"""Parameter grid search for strategy optimization (reference: Backtrader)."""
from __future__ import annotations

import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OptimizationResult:
    """Result of one parameter combination."""

    params: dict[str, Any]
    total_return: float
    sharpe: float
    max_drawdown: float
    win_rate: float
    rank: int = 0


@dataclass(frozen=True)
class OptimizationReport:
    """Full grid search results."""

    strategy_type: str
    sort_by: str
    total_combinations: int
    results: list[OptimizationResult]
    best_params: dict[str, Any] | None


def generate_combinations(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Generate all parameter combinations from a grid.

    Args:
        param_grid: Dict mapping parameter names to lists of values.

    Returns:
        List of parameter dicts, one per combination.
    """
    if not param_grid:
        return []

    keys = sorted(param_grid.keys())
    values = [param_grid[k] for k in keys]

    return [
        dict(zip(keys, combo, strict=False))
        for combo in itertools.product(*values)
    ]


def validate_grid(
    param_grid: dict[str, list[Any]],
    max_combinations: int = 100,
) -> list[str]:
    """Validate a parameter grid and return error messages."""
    errors: list[str] = []

    if not param_grid:
        errors.append("param_grid must not be empty")
        return errors

    total = 1
    for name, values in param_grid.items():
        if not name or not isinstance(name, str):
            errors.append("parameter name must be a non-empty string")
        if not isinstance(values, list) or len(values) == 0:
            errors.append(f"parameter '{name}' must have at least one value")
        if len(values) > 20:
            errors.append(f"parameter '{name}' has too many values (max 20)")
        total *= len(values)

    if total > max_combinations:
        errors.append(
            f"grid produces {total} combinations (max {max_combinations})"
        )

    return errors


def run_grid_search(
    strategy_type: str,
    param_grid: dict[str, list[Any]],
    run_backtest_fn: Callable[[dict[str, Any]], dict[str, Any]],
    sort_by: str = "sharpe",
) -> OptimizationReport:
    """Run backtests for all parameter combinations and rank results.

    Args:
        strategy_type: Strategy to optimize.
        param_grid: Parameter grid (name -> list of values).
        run_backtest_fn: Function that takes params dict and returns metrics.
        sort_by: Metric to sort by ("sharpe", "total_return", "max_drawdown").

    Returns:
        OptimizationReport with ranked results.
    """
    combinations = generate_combinations(param_grid)
    if not combinations:
        return OptimizationReport(
            strategy_type=strategy_type,
            sort_by=sort_by,
            total_combinations=0,
            results=[],
            best_params=None,
        )

    results: list[OptimizationResult] = []

    for params in combinations:
        try:
            metrics = run_backtest_fn(params)
            if not isinstance(metrics, dict):
                logger.warning("[optimizer] backtest returned non-dict for %s", params)
                continue

            result = OptimizationResult(
                params=params,
                total_return=float(metrics.get("total_return", 0.0)),
                sharpe=float(metrics.get("sharpe", 0.0)),
                max_drawdown=float(metrics.get("max_drawdown", 0.0)),
                win_rate=float(metrics.get("win_rate", 0.0)),
            )
            results.append(result)

        except Exception as exc:
            logger.warning("[optimizer] backtest failed for %s: %s", params, exc)

    if sort_by == "max_drawdown":
        results.sort(key=lambda r: r.max_drawdown)  # Lower is better
    else:
        results.sort(
            key=lambda r: getattr(r, sort_by, 0.0),
            reverse=True,
        )

    ranked = []
    for i, result in enumerate(results):
        ranked.append(
            OptimizationResult(
                params=result.params,
                total_return=result.total_return,
                sharpe=result.sharpe,
                max_drawdown=result.max_drawdown,
                win_rate=result.win_rate,
                rank=i + 1,
            )
        )

    best = ranked[0].params if ranked else None

    return OptimizationReport(
        strategy_type=strategy_type,
        sort_by=sort_by,
        total_combinations=len(combinations),
        results=ranked,
        best_params=best,
    )


def report_to_dict(report: OptimizationReport) -> dict[str, Any]:
    """Convert an OptimizationReport to a JSON-serializable dict."""
    return {
        "strategy_type": report.strategy_type,
        "sort_by": report.sort_by,
        "total_combinations": report.total_combinations,
        "best_params": report.best_params,
        "results": [
            {
                "rank": r.rank,
                "params": r.params,
                "total_return": r.total_return,
                "sharpe": r.sharpe,
                "max_drawdown": r.max_drawdown,
                "win_rate": r.win_rate,
            }
            for r in report.results
        ],
    }
