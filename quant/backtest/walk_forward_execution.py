"""Single-run and fold execution helpers for walk-forward analysis."""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date
from typing import Any

from quant.backtest.walk_forward_types import WFFoldResult, WFWindow
from quant.backtest.walk_forward_utils import _safe_strip

log = logging.getLogger(__name__)


def _run_single_backtest(config: dict[str, Any]) -> dict[str, Any]:
    """Run one backtest, injecting bars when they are already available."""
    from quant.services import BacktestService
    injected_bars = config.pop("_bars", None)
    run_config = dict(config)
    run_config.pop("start", None)
    run_config.pop("end", None)
    if injected_bars is None:
        run_config["start"] = config.get("start")
        run_config["end"] = config.get("end")
        result = BacktestService().run(run_config)
        return result if isinstance(result, dict) else {}

    from quant.backtest.strategy import generate_signals
    from quant.engine_v2 import run_next_open
    from quant.policies import CostPolicy, ExecutionPolicy
    params = config.get("params", {})
    cost = CostPolicy(
        fee_rate=config.get("fee_rate", 0.0003),
        slippage_rate=config.get("slippage_rate", 0.001),
    )
    execution = ExecutionPolicy(
        timing="next_open",
        delay_bars=params.get("delay_bars", 1),
        max_wait_bars=params.get("max_wait_bars", 10),
    )
    signals = generate_signals(
        injected_bars, config.get("type", "ma_cross"), params)
    cash = float(config.get("cash", 100000))
    nav, trades = run_next_open(injected_bars, signals, cost, execution, cash)
    return {"nav": nav, "trades": trades, "metrics": _metrics_from_nav(nav)}


def _metrics_from_nav(nav: list[dict[str, Any]] | list[float]) -> dict[str, float]:
    from quant.backtest.performance import PerformanceEngine
    # Convert list[float] to list[dict[str, Any]] if needed
    nav_list: list[dict[str, Any]]
    if nav and isinstance(nav[0], float):
        nav_list = [{"date": f"day_{i}", "value": v} for i, v in enumerate(nav)]
    else:
        nav_list = nav  # type: ignore[assignment]
    metrics = PerformanceEngine.compute(nav_list, None)
    return {
        "total_return": metrics.total_return,
        "annual_return": metrics.annual_return,
        "max_drawdown": metrics.max_drawdown,
        "sharpe": metrics.sharpe,
        "win_rate": metrics.win_rate,
        "days": metrics.days,
        "final_value": metrics.final_value,
    }


def _run_window_backtests(config: dict[str, Any],
                          bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
                          window: WFWindow) -> tuple[dict[str, Any], dict[str, Any]]:
    is_bars = bar_slices_fn(window.train_start, window.train_end)
    oos_bars = bar_slices_fn(window.test_start, window.test_end)

    is_config = dict(config)
    is_config["start"] = window.train_start.isoformat()
    is_config["end"] = window.train_end.isoformat()
    is_config["params"] = window.best_params or is_config.get("params", {})
    is_config["_bars"] = is_bars

    oos_config = dict(config)
    oos_config["start"] = window.test_start.isoformat()
    oos_config["end"] = window.test_end.isoformat()
    oos_config["params"] = window.best_params or oos_config.get("params", {})
    oos_config["_bars"] = oos_bars
    return _run_single_backtest(is_config), _run_single_backtest(oos_config)


def _similarity_for_window(bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
                           window: WFWindow) -> tuple[object | None, str | None]:
    try:
        from quant.backtest.kline_similarity import analyze_wf_similarity
        all_bars = bar_slices_fn(window.train_start, window.test_end)
        analysis = analyze_wf_similarity(
            bars=all_bars,
            windows=[window],
            window=20,
            horizon=10,
            metric="dtw",
            top_k=5,
            normalize="zscore",
            dtw_window=None,
            min_gap=5,
        )
        if analysis.results:
            result = analysis.results[0]
        return None, f"window {window.index}: 相似性分析无匹配结果"
    except Exception as exc:
        log.warning("[WF] window %d similarity analysis failed: %s",
                    window.index, exc)
        return None, (
            f"window {window.index}: 相似性分析失败 ({type(exc).__name__})"
        )
    else:
        return result, None


def _execute_folds(config: dict[str, Any],
                   bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
                   windows: list[WFWindow],
                   similarity_search: bool) -> tuple[list[WFFoldResult], list[list[dict[str, float]]], list[str]]:
    folds: list[WFFoldResult] = []
    equity_chunks: list[list[dict[str, float]]] = []
    warnings: list[str] = []

    for window in windows:
        log.info("[WF] window %d: IS=[%s, %s] OOS=[%s, %s] params=%s",
                 window.index, window.train_start, window.train_end,
                 window.test_start, window.test_end, window.best_params)
        try:
            is_run, oos_run = _run_window_backtests(
                config, bar_slices_fn, window)
            if not oos_run.get("nav"):
                warnings.append(f"window {window.index}: OOS 数据为空")
                continue
            similarity_result = None
            if similarity_search:
                similarity_result, similarity_warning = _similarity_for_window(
                    bar_slices_fn, window)
                if similarity_warning:
                    warnings.append(similarity_warning)
            folds.append(WFFoldResult(
                window=window,
                is_metrics=is_run.get("metrics", {}),
                oos_metrics=oos_run.get("metrics", {}),
                is_run=_safe_strip(is_run),
                oos_run=_safe_strip(oos_run),
                oos_full_nav=oos_run.get("nav", []),
                similarity_analysis=similarity_result,
            ))
            equity_chunks.append(oos_run["nav"])
        except Exception as exc:
            log.exception("[WF] window %d failed", window.index)
            warnings.append(f"window {window.index}: {type(exc).__name__}: {exc}")
    return folds, equity_chunks, warnings


def _aggregate_similarity(bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
                          folds: list[WFFoldResult]) -> object | None:
    if not folds:
        return None
    try:
        from quant.backtest.kline_similarity import analyze_wf_similarity
        all_bars = bar_slices_fn(
            folds[0].window.train_start, folds[-1].window.test_end)
        return analyze_wf_similarity(
            bars=all_bars,
            windows=[fold.window for fold in folds],
            window=20,
            horizon=10,
            metric="dtw",
            top_k=5,
            normalize="zscore",
            dtw_window=None,
            min_gap=5,
        )
    except Exception as exc:
        log.warning("[WF] K-line similarity aggregation failed: %s", exc)
        return None
