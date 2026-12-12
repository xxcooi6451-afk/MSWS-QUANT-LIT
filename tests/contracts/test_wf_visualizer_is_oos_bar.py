"""Contract tests for the Walk-Forward IS/OOS Sharpe bar chart."""

from __future__ import annotations

from datetime import date

from quant.backtest.walk_forward_types import WFFoldResult, WFResult, WFWindow
from quant.backtest.wf_visualizer import _render_is_oos_bar_svg


def _fold(index: int, is_sharpe: float, oos_sharpe: float) -> WFFoldResult:
    return WFFoldResult(
        window=WFWindow(
            index=index,
            train_start=date(2024, 1, 1),
            train_end=date(2024, 2, 1),
            test_start=date(2024, 2, 2),
            test_end=date(2024, 3, 1),
            best_params={},
        ),
        is_metrics={"sharpe": is_sharpe},
        oos_metrics={"sharpe": oos_sharpe},
        is_run={},
        oos_run={},
        oos_full_nav=[],
    )


def _wf_result(*, empty: bool = False) -> WFResult:
    folds = (
        []
        if empty
        else [
            _fold(0, is_sharpe=1.2, oos_sharpe=0.8),
            _fold(1, is_sharpe=-0.5, oos_sharpe=0.4),
        ]
    )
    return WFResult(
        config={},
        folds=folds,
        oos_equity=[],
        oos_metrics={},
        aggregated_metrics={},
        deflated_sharpe=0.0,
        n_windows=len(folds),
        warnings=[],
    )


def test_is_oos_bar_locks_bars_zero_line_labels_title_and_legend():
    svg = _render_is_oos_bar_svg(_wf_result())

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert "IS vs OOS Sharpe（按窗口）" in svg
    assert ">W0<" in svg
    assert ">W1<" in svg
    assert ">IS<" in svg
    assert ">OOS<" in svg
    assert svg.count('fill="#1a9c5a"') == 3
    assert svg.count('fill="#d94040"') == 3
    assert 'stroke="#1a1a2e" stroke-width="1"' in svg


def test_is_oos_bar_empty_result_returns_empty_chart():
    svg = _render_is_oos_bar_svg(_wf_result(empty=True))

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert "IS vs OOS Sharpe（按窗口）" not in svg
    assert "<rect" not in svg
