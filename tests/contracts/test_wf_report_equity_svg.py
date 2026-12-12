"""Contract tests for the Walk-Forward report equity chart."""

from __future__ import annotations

from datetime import date

from quant.backtest.walk_forward_types import WFFoldResult, WFResult, WFWindow
from quant.backtest.wf_report import _equity_svg


def _wf_result(*, empty: bool = False) -> WFResult:
    oos_equity = [] if empty else [
        {"date": "2024-01-01", "value": 100.0},
        {"date": "2024-01-02", "value": 110.0},
        {"date": "2024-01-03", "value": 105.0},
        {"date": "2024-01-04", "value": 120.0},
    ]
    fold = WFFoldResult(
        window=WFWindow(
            index=0,
            train_start=date(2024, 1, 1),
            train_end=date(2024, 1, 2),
            test_start=date(2024, 1, 3),
            test_end=date(2024, 1, 4),
            best_params={},
        ),
        is_metrics={"sharpe": 1.2, "total_return": 0.15},
        oos_metrics={"sharpe": 0.8, "total_return": 0.05},
        is_run={},
        oos_run={},
        oos_full_nav=[],
    )
    return WFResult(
        config={},
        folds=[fold],
        oos_equity=oos_equity,
        oos_metrics={},
        aggregated_metrics={},
        deflated_sharpe=1.5,
        n_windows=1,
        warnings=[],
    )


def test_equity_svg_locks_curve_area_is_overlay_and_labels():
    svg = _equity_svg(_wf_result())

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert svg.count("<polyline") == 1
    assert svg.count("<polygon") == 1
    assert svg.count('fill="#1a9c5a" opacity="0.08"') == 1
    assert "2024-01" in svg
    assert ">OOS<" in svg
    assert ">IS 区间<" in svg
    assert ">净值<" in svg
    assert 'stroke-dasharray="4,2"' in svg


def test_equity_svg_empty_result_uses_placeholder():
    svg = _equity_svg(_wf_result(empty=True))

    assert "无 OOS 数据" in svg
    assert "<svg" not in svg
