"""OOS aggregation and Deflated Sharpe metrics for walk-forward analysis."""
from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from quant.backtest.walk_forward_utils import _mean, _median, _std

if TYPE_CHECKING:
    from quant.backtest.walk_forward_types import WFFoldResult


def _stitch_oos_equity(
    folds: Sequence[WFFoldResult],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Stitch OOS windows into one equity curve and simple return series."""
    if not folds:
        return [], []

    # Round 4 audit P1: significantly overlapping OOS windows double-count
    # returns and inflate Sharpe. generate_windows already warns; stitching
    # warns again here so users see the consequence at result-construction
    # time. Boundary-equal dates are the sequential-window design and are
    # silent. Mock folds that reuse the same window index are skipped.
    for prev, curr in zip(folds, folds[1:], strict=False):
        if prev.window.index >= curr.window.index:
            continue
        if prev.window.test_end > curr.window.test_start:
            import warnings
            warnings.warn(
                f"OOS windows overlap: fold {prev.window.index} test ends "
                f"{prev.window.test_end} but fold {curr.window.index} test "
                f"starts {curr.window.test_start}; stitched equity will "
                f"double-count overlapping-period returns",
                UserWarning,
                stacklevel=2,
            )

    cash = float(config.get("cash", 100000))
    stitched: list[dict[str, Any]] = []
    returns: list[float] = []
    previous_final_value = cash

    for fold in folds:
        nav = fold.oos_full_nav or fold.oos_run.get("nav", [])
        if not nav:
            continue
        base_value = nav[0]["value"]
        if base_value == 0:
            continue
        scale = previous_final_value / base_value
        previous_day_value = previous_final_value
        for bar in nav:
            value = bar["value"] * scale
            stitched.append({"date": bar["date"], "value": round(value, 2)})
            returns.append(
                value / previous_day_value - 1 if previous_day_value > 0 else 0)
            previous_day_value = value
        previous_final_value = stitched[-1]["value"]
    return stitched, returns


def _aggregate_folds(folds: Sequence[WFFoldResult]) -> dict[str, Any]:
    """Compute cross-window IS/OOS statistics and degradation summaries."""
    is_sharpes = [fold.is_metrics.get("sharpe", 0) for fold in folds]
    oos_sharpes = [fold.oos_metrics.get("sharpe", 0) for fold in folds]
    is_returns = [fold.is_metrics.get("total_return", 0) for fold in folds]
    oos_returns = [fold.oos_metrics.get("total_return", 0) for fold in folds]
    degradations = [fold.is_degradation for fold in folds]

    return {
        "is_sharpe": {
            "mean": _mean(is_sharpes), "median": _median(is_sharpes),
            "std": _std(is_sharpes),
            "min": min(is_sharpes) if is_sharpes else 0,
            "max": max(is_sharpes) if is_sharpes else 0,
        },
        "oos_sharpe": {
            "mean": _mean(oos_sharpes), "median": _median(oos_sharpes),
            "std": _std(oos_sharpes),
            "min": min(oos_sharpes) if oos_sharpes else 0,
            "max": max(oos_sharpes) if oos_sharpes else 0,
        },
        "is_return": {"mean": _mean(is_returns), "median": _median(is_returns)},
        "oos_return": {"mean": _mean(oos_returns), "median": _median(oos_returns)},
        "degradation": {
            "mean": _mean(degradations), "median": _median(degradations),
            "max": max(degradations) if degradations else 0,
        },
        "n_folds": len(folds),
    }


def _aggregate_oos_metrics(returns: list[float], cash0: float) -> dict[str, Any]:
    """Compute whole-OOS metrics from the stitched return series."""
    if not returns:
        return {"total_return": 0, "annual_return": 0, "max_drawdown": 0,
                "sharpe": 0, "win_rate": 0, "days": 0, "final_value": cash0}

    nav_values = [cash0]
    for daily_return in returns:
        nav_values.append(nav_values[-1] * (1 + daily_return))
    equity = [
        {"date": f"d{index}", "value": round(value, 2)}
        for index, value in enumerate(nav_values)
    ]
    from quant.backtest.performance import PerformanceEngine
    metrics = PerformanceEngine.compute(equity, None)
    return {
        "total_return": metrics.total_return,
        "annual_return": metrics.annual_return,
        "max_drawdown": metrics.max_drawdown,
        "sharpe": metrics.sharpe,
        "win_rate": metrics.win_rate,
        "days": metrics.days,
        "final_value": metrics.final_value,
    }


def deflated_sharpe_score(
    strategy_returns: Sequence[float],
    n_trials: int = 1,
    benchmark_sharpe: float = 0.0,
    trading_days_per_year: int = 244,
) -> float:
    """Compute the Deflated Sharpe Score with a bounded z-score output."""
    if len(strategy_returns) < 30:
        return 0.0

    returns = list(strategy_returns)
    n_obs = len(returns)
    mean = statistics.mean(returns)
    standard_deviation = statistics.pstdev(returns)
    if standard_deviation == 0:
        return 3.0 if mean > 0 else 0.0

    sharpe = (mean / standard_deviation) * math.sqrt(trading_days_per_year)
    skewness = _skewness(returns, mean, standard_deviation)
    kurtosis = _kurtosis(returns, mean, standard_deviation)
    denominator = (
        1 - skewness * sharpe + ((kurtosis - 1) / 4) * sharpe ** 2)
    if denominator <= 0:
        return 0.0

    expected_max_sharpe = (
        _expected_max_sharpe(n_trials, n_obs, kurtosis)
        if n_trials > 1 else 0.0
    )
    adjusted_benchmark = max(benchmark_sharpe, expected_max_sharpe)
    score = (
        (sharpe - adjusted_benchmark)
        * math.sqrt(n_obs - 1) / denominator
    )
    return max(-3.0, min(3.0, round(score, 4)))


def _expected_max_sharpe(n_trials: int, n_obs: int, kurtosis: float) -> float:
    """Approximate the expected maximum Sharpe under multiple testing."""
    if n_trials <= 1:
        return 0.0
    base = math.sqrt(2 * math.log(n_trials))
    correction = (kurtosis / 6.0) * base
    return base + correction + math.log(max(n_obs, 2)) / 4


def deflated_sharpe_probability(
    strategy_returns: Sequence[float],
    n_trials: int = 1,
    benchmark_sharpe: float = 0.0,
    trading_days_per_year: int = 244,
) -> float:
    """Return the left-tail probability for the Deflated Sharpe Score."""
    score = deflated_sharpe_score(
        strategy_returns,
        n_trials=n_trials,
        benchmark_sharpe=benchmark_sharpe,
        trading_days_per_year=trading_days_per_year,
    )
    return statistics.NormalDist().cdf(score)


def deflated_sharpe_ratio(
    strategy_returns: Sequence[float],
    n_trials: int = 1,
    benchmark_sharpe: float = 0.0,
    trading_days_per_year: int = 244,
) -> float:
    """Compatibility alias for the Deflated Sharpe Score."""
    return deflated_sharpe_score(
        strategy_returns,
        n_trials=n_trials,
        benchmark_sharpe=benchmark_sharpe,
        trading_days_per_year=trading_days_per_year,
    )


def _skewness(values: Sequence[float], mean: float, sd: float) -> float:
    n_obs = len(values)
    if n_obs < 3 or sd == 0:
        return 0.0
    return sum((value - mean) ** 3 for value in values) / (n_obs * sd ** 3)


def _kurtosis(values: Sequence[float], mean: float, sd: float) -> float:
    n_obs = len(values)
    if n_obs < 4 or sd == 0:
        return 3.0
    return sum((value - mean) ** 4 for value in values) / (n_obs * sd ** 4)
