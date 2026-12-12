"""Parameter and factor search for walk-forward windows."""
from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Sequence
from datetime import date
from typing import TYPE_CHECKING, Any

import pandas as pd

from quant.backtest.walk_forward_execution import _run_single_backtest

if TYPE_CHECKING:
    from quant.backtest.walk_forward_types import WFWindow

log = logging.getLogger(__name__)


def search_best_params(
    bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
    windows: Sequence[WFWindow],
    base_config: dict[str, Any],
    param_grid: dict[str, Sequence[Any]],
    score_key: str = "sharpe",
    descending: bool = True,
) -> list[WFWindow]:
    """Select the best in-sample parameters for each window."""
    if not param_grid:
        return list(windows)

    from quant.backtest.walk_forward_utils import _grid_iter
    combinations = list(_grid_iter(param_grid))
    updated: list[WFWindow] = []
    for window in windows:
        is_bars = bar_slices_fn(window.train_start, window.train_end)
        best_score = None
        best_params = None
        for combination in combinations:
            config = dict(base_config)
            config["params"] = {
                **(base_config.get("params") or {}), **combination,
            }
            config["start"] = window.train_start.isoformat()
            config["end"] = window.train_end.isoformat()
            config["_bars"] = is_bars
            try:
                result = _run_single_backtest(config)
                score = result["metrics"].get(score_key, 0)
            except Exception as exc:
                log.warning(
                    "[WF] param search failed on window=%d combo=%s: %s",
                    window.index, combination, exc)
                continue
            if best_score is None or (
                (score > best_score) if descending else (score < best_score)
            ):
                best_score = score
                best_params = combination

        updated.append(dataclasses.replace(
            window,
            best_params=best_params or dict(base_config.get("params") or {}),
        ))
    return updated


def _factor_reports(close: pd.Series, volume: pd.Series,
                    forward_returns: pd.Series) -> list[Any]:
    from quant.factors.mining.ic_evaluator import evaluate_factor
    from quant.factors.mining.operators import OPERATORS

    reports: list[Any] = []
    for operator in OPERATORS:
        try:
            factor = (
                operator.apply(close, volume)
                if operator.need_volume else operator.apply(close, None)
            )
            if factor is None or factor.empty:
                continue
            aligned_factor = factor.reindex(forward_returns.index)
            aligned_returns = forward_returns.reindex(forward_returns.index)
            report = evaluate_factor(aligned_factor, aligned_returns)
            if report is not None and hasattr(report, "icir"):
                reports.append(report)
        except Exception:
            continue
    return reports


def _is_too_correlated(operator: Any, close: pd.Series, volume: pd.Series,
                       selected_report: Any, forward_returns: pd.Series,
                       max_pair_corr: float) -> bool:
    from scipy.stats import spearmanr

    from quant.factors.mining.operators import OPERATORS

    selected_name = selected_report.factor_name
    selected_operator = next(
        (item for item in OPERATORS if item.name == selected_name), None)
    if selected_operator is None:
        return False
    new_factor = (
        operator.apply(close, volume)
        if operator.need_volume else operator.apply(close, None)
    ).reindex(forward_returns.index)
    selected_factor = (
        selected_operator.apply(close, volume)
        if selected_operator.need_volume
        else selected_operator.apply(close, None)
    ).reindex(forward_returns.index)
    valid = ~(new_factor.isna() | selected_factor.isna())
    if valid.sum() < 3:
        return False
    correlation, _ = spearmanr(
        new_factor.loc[valid].values,
        selected_factor.loc[valid].values,
    )
    return abs(float(correlation)) >= max_pair_corr


def _select_factor_reports(reports: list[Any], close: pd.Series, volume: pd.Series,
                           forward_returns: pd.Series, min_icir: float,
                           max_pair_corr: float, max_factors: int) -> list[Any]:
    from quant.factors.mining.operators import OPERATORS
    selected: list[Any] = []
    for report in reports:
        if len(selected) >= max_factors or abs(report.icir) < min_icir:
            break
        operator = next(
            (item for item in OPERATORS if item.name == report.factor_name),
            None)
        if operator is None:
            continue
        if selected and max_pair_corr < 1.0:
            try:
                if any(_is_too_correlated(
                        operator, close, volume, selected_report,
                        forward_returns, max_pair_corr)
                       for selected_report in selected):
                    continue
            except Exception as exc:
                log.warning(
                    "[wf] 因子相关过滤跳过（%s: %s）——若因 scipy 缺失，"
                    "相关约束实际未生效", type(exc).__name__, exc)
                continue
        selected.append(report)
    return selected


def _weight_factor_reports(reports: list[Any]) -> tuple[dict[str, float], list[str]]:
    icir_values = {report.factor_name: abs(report.icir) for report in reports}
    total = sum(icir_values.values())
    if total <= 0:
        weights = {
            report.factor_name: 1.0 / len(reports) for report in reports
        }
    else:
        weights = {name: value / total for name, value in icir_values.items()}
    return weights, [report.factor_name for report in reports]


def _direct_factor_search(
    bars: list[dict[str, Any]],
    *,
    min_icir: float = 0.3,
    max_pair_corr: float = 0.7,
    max_factors: int = 10,
    forward_horizon: int = 5,
) -> tuple[dict[str, float], list[str]]:
    """Run greedy factor selection over one symbol's bar series."""
    if not bars or len(bars) < forward_horizon * 3:
        return {}, []

    dates = pd.DatetimeIndex([
        bar["date"] if isinstance(bar["date"], str)
        else bar["date"].isoformat()
        for bar in bars
    ])
    close = pd.Series(
        [float(bar["close"]) for bar in bars], index=dates, name="close")
    volume = pd.Series(
        [float(bar.get("volume", 1_000_000)) for bar in bars],
        index=dates, name="volume")
    forward_returns = close.pct_change(forward_horizon).shift(-forward_horizon)
    reports = _factor_reports(close, volume, forward_returns)
    reports.sort(key=lambda report: -abs(report.icir))
    selected = _select_factor_reports(
        reports, close, volume, forward_returns, min_icir,
        max_pair_corr, max_factors)
    if not selected:
        return {}, []
    return _weight_factor_reports(selected)


def _empty_factor_window(window: WFWindow, base_config: dict[str, Any]) -> WFWindow:
    return dataclasses.replace(
        window,
        best_params={
            **(base_config.get("params") or {}),
            "factor_weights": {},
            "selected_factors": [],
        },
    )


def search_best_factors(
    bar_slices_fn: Callable[[date, date], list[dict[str, float]]],
    windows: Sequence[WFWindow],
    base_config: dict[str, Any],
    *,
    min_icir: float = 0.3,
    max_pair_corr: float = 0.7,
    max_factors: int = 10,
    forward_horizon: int = 5,
    direct_factor_search: Callable[..., tuple[dict[str, float], list[str]]] | None = None,
) -> tuple[list[WFWindow], list[str]]:
    """Select factors per training window while isolating individual failures."""
    direct_search = direct_factor_search or _direct_factor_search
    updated: list[WFWindow] = []
    warnings: list[str] = []

    for window in windows:
        try:
            is_bars = bar_slices_fn(window.train_start, window.train_end)
            if len(is_bars) < forward_horizon * 5:
                log.warning(
                    "[WF Factor] window %d: bars=%d < minimum, skipping",
                    window.index, len(is_bars))
                warnings.append(
                    f"window {window.index}: 数据不足（{len(is_bars)} 天）"
                    "跳过因子搜索")
                updated.append(_empty_factor_window(window, base_config))
                continue

            factor_weights, selected_factors = direct_search(
                bars=is_bars,
                min_icir=min_icir,
                max_pair_corr=max_pair_corr,
                max_factors=max_factors,
                forward_horizon=forward_horizon,
            )
            if not selected_factors:
                warnings.append(
                    f"window {window.index}: 未找到满足 ICIR>{min_icir} 的因子")
                updated.append(_empty_factor_window(window, base_config))
                continue

            log.info(
                "[WF Factor] window %d: selected %d factors → weights=%s",
                window.index, len(selected_factors),
                {key: round(value, 4) for key, value in factor_weights.items()})
            updated.append(dataclasses.replace(
                window,
                best_params={
                    **(base_config.get("params") or {}),
                    "factor_weights": factor_weights,
                    "selected_factors": selected_factors,
                },
            ))
        except Exception as exc:
            log.exception("[WF Factor] window %d failed: %s", window.index, exc)
            warnings.append(
                f"window {window.index}: {type(exc).__name__}: {exc}")
            updated.append(_empty_factor_window(window, base_config))
    return updated, warnings
