"""Walk-forward compatibility entrypoint and orchestration.

The engine is split into focused layers:
  types     -> dataclasses and window generation
  search    -> parameter and factor search
  execution -> single-run and fold execution
  metrics   -> OOS aggregation and Deflated Sharpe statistics
  utils     -> dates, grids, statistics, serialization, and persistence

This module keeps the historical public namespace stable for callers and tests.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

__all__ = [
    "WFResult",
    "WFFoldResult",
    "WFWindow",
    "generate_windows",
    "walk_forward",
    "search_best_params",
    "search_best_factors",
]

from quant.backtest.walk_forward_execution import (
    _aggregate_similarity,
    _execute_folds,
)
from quant.backtest.walk_forward_metrics import (
    _aggregate_folds,
    _aggregate_oos_metrics,
    _stitch_oos_equity,
    deflated_sharpe_score,
)
from quant.backtest.walk_forward_metrics import (
    _expected_max_sharpe as _expected_max_sharpe,
)
from quant.backtest.walk_forward_metrics import _kurtosis as _kurtosis
from quant.backtest.walk_forward_metrics import _skewness as _skewness
from quant.backtest.walk_forward_metrics import (
    deflated_sharpe_probability as deflated_sharpe_probability,
)
from quant.backtest.walk_forward_metrics import (
    deflated_sharpe_ratio as deflated_sharpe_ratio,
)
from quant.backtest.walk_forward_search import (
    _direct_factor_search,
    search_best_params,
)
from quant.backtest.walk_forward_types import (
    WFFoldResult,
    WFResult,
    WFWindow,
    generate_windows,
)
from quant.backtest.walk_forward_utils import (
    _add_days as _add_days,
)
from quant.backtest.walk_forward_utils import (
    _add_months as _add_months,
)
from quant.backtest.walk_forward_utils import (
    _effective_n_trials,
    _grid_size,
    _persist,
)
from quant.backtest.walk_forward_utils import _grid_iter as _grid_iter
from quant.backtest.walk_forward_utils import (
    _sim_analysis_to_dict as _sim_analysis_to_dict,
)
from quant.backtest.walk_forward_utils import (
    _sim_result_to_dict as _sim_result_to_dict,
)
from quant.backtest.walk_forward_utils import _to_date as _to_date

log = logging.getLogger(__name__)


def search_best_factors(
    bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
    windows: Sequence[WFWindow],
    base_config: dict[str, Any],
    *,
    min_icir: float = 0.3,
    max_pair_corr: float = 0.7,
    max_factors: int = 10,
    forward_horizon: int = 5,
) -> tuple[list[WFWindow], list[str]]:
    """Search factors while preserving the historical patch point."""
    from quant.backtest.walk_forward_search import search_best_factors as impl
    return impl(
        bar_slices_fn,
        windows,
        base_config,
        min_icir=min_icir,
        max_pair_corr=max_pair_corr,
        max_factors=max_factors,
        forward_horizon=forward_horizon,
        direct_factor_search=_direct_factor_search,
    )


def _resolve_bar_slices(
    config: dict[str, Any],
    bar_slices_fn: Callable[[date, date], list[dict[str, float]]] | None,
) -> Callable[[date, date], list[dict[str, float]]]:
    if bar_slices_fn is not None:
        return bar_slices_fn
    try:
        from quant.data.provider import get_klines
    except ImportError as exc:
        raise RuntimeError(
            "walk_forward 需要 bar_slices_fn 或 quant.data.provider.get_klines；"
            "不允许在 quant/backtest 内调用网络（违反 G7 立法）"
        ) from exc

    def default_bars(start: date, end: date) -> list[dict[str, float]]:
        bars = get_klines(config["code"], start.isoformat(), end.isoformat())
        return bars if isinstance(bars, list) else []
    return default_bars


def _prepare_windows(
    config: dict[str, Any],
    bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
    train_months: int,
    test_months: int,
    step_months: int,
    param_grid: dict[str, Sequence[Any]] | None,
    score_key: str,
    factor_search: bool,
) -> tuple[list[WFWindow], list[str]]:
    windows = generate_windows(
        start=config["start"],
        end=config["end"],
        train_months=train_months,
        test_months=test_months,
        step_months=step_months,
    )
    if not windows:
        raise ValueError(
            f"数据范围 [{config['start']}, {config['end']}] "
            "不足以生成至少 1 个 walk-forward 窗口")

    warnings: list[str] = []
    if param_grid:
        log.info("[WF] param search: %d combinations × %d windows",
                 _grid_size(param_grid), len(windows))
        windows = search_best_params(
            bar_slices_fn, windows, config, param_grid, score_key=score_key)

    if factor_search:
        log.info("[WF] factor search: greedy_search per window")
        windows, factor_warnings = search_best_factors(
            bar_slices_fn, windows, config,
            min_icir=0.01,
            max_pair_corr=0.7,
            max_factors=10,
            forward_horizon=5,
        )
        warnings.extend(factor_warnings)
    return windows, warnings


def _build_wf_result(
    config: dict[str, Any],
    folds: list[WFFoldResult],
    bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
    train_months: int,
    test_months: int,
    step_months: int,
    param_grid: dict[str, Sequence[Any]] | None,
    factor_search: bool,
    similarity_search: bool,
    warnings: list[str],
) -> WFResult:
    oos_equity, stitched_returns = _stitch_oos_equity(folds, config)
    aggregated = _aggregate_folds(folds)
    oos_metrics = _aggregate_oos_metrics(
        stitched_returns, config.get("cash", 100000))
    n_trials = _effective_n_trials(param_grid, factor_search)
    dsr = deflated_sharpe_score(
        strategy_returns=stitched_returns,
        n_trials=n_trials,
        benchmark_sharpe=0.0,
    )
    similarity = (
        _aggregate_similarity(bar_slices_fn, folds)
        if similarity_search else None
    )
    result = WFResult(
        config={
            "train_months": train_months,
            "test_months": test_months,
            "step_months": step_months,
            "param_grid": param_grid,
            "factor_search": factor_search,
            "similarity_search": similarity_search,
            **config,
            "n_trials": n_trials,
        },
        folds=folds,
        oos_equity=oos_equity,
        oos_metrics=oos_metrics,
        aggregated_metrics=aggregated,
        deflated_sharpe=dsr,
        n_windows=len(folds),
        warnings=warnings,
        similarity=similarity,
    )
    log.info("[WF] complete: %d windows, OOS sharpe=%.2f, DSR=%.3f",
             len(folds), oos_metrics.get("sharpe", 0), dsr)
    return result


def walk_forward(
    config: dict[str, Any],
    bar_slices_fn: Callable[[date, date], list[dict[str, float]]] | None = None,
    train_months: int = 24,
    test_months: int = 6,
    step_months: int = 3,
    param_grid: dict[str, Sequence[Any]] | None = None,
    score_key: str = "sharpe",
    persist_dir: Path | None = None,
    persist_id_prefix: str = "wf",
    factor_search: bool = False,
    similarity_search: bool = False,
) -> WFResult:
    """Run walk-forward validation and return one stitched OOS result."""
    bar_slices = _resolve_bar_slices(config, bar_slices_fn)
    windows, warnings = _prepare_windows(
        config, bar_slices, train_months, test_months, step_months,
        param_grid, score_key, factor_search)

    folds, _equity_chunks, execution_warnings = _execute_folds(
        config, bar_slices, windows, similarity_search)
    warnings.extend(execution_warnings)
    if not folds:
        raise ValueError(f"所有 walk-forward 窗口均失败：{warnings}")

    result = _build_wf_result(
        config, folds, bar_slices, train_months, test_months, step_months,
        param_grid, factor_search, similarity_search, warnings)
    if persist_dir is not None:
        _persist(result, persist_dir, persist_id_prefix)
    return result
