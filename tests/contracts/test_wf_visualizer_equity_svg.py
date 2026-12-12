import re
from datetime import date

import pytest

from quant.backtest.walk_forward_types import WFFoldResult, WFResult, WFWindow
from quant.backtest.wf_visualizer import _render_equity_svg


def _equity_result(*, empty: bool = False) -> WFResult:
    oos_equity = [] if empty else [
        {"date": date(2024, 1, 1), "value": 100.0},
        {"date": date(2024, 1, 2), "value": 110.0},
        {"date": date(2024, 1, 3), "value": 105.0},
        {"date": date(2024, 1, 4), "value": 120.0},
    ]
    folds = [] if empty else [
        WFFoldResult(
            window=WFWindow(
                index=1,
                train_start=date(2024, 1, 2),
                train_end=date(2024, 1, 3),
                test_start=date(2024, 1, 4),
                test_end=date(2024, 1, 5),
            ),
            is_metrics={},
            oos_metrics={},
            is_run={},
            oos_run={},
        )
    ]
    return WFResult(
        config={},
        folds=folds,
        oos_equity=oos_equity,
        oos_metrics={},
        aggregated_metrics={},
        deflated_sharpe=0.0,
        n_windows=len(folds),
    )


def test_equity_svg_locks_curve_area_labels_and_is_overlay():
    svg = _render_equity_svg(_equity_result())

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert svg.count("<polyline") == 1
    assert svg.count("<polygon") == 1
    assert "2024-01" in svg
    assert "OOS 净值曲线（拼接）" in svg
    assert "IS 区间" in svg


def test_equity_svg_empty_result_returns_valid_empty_chart():
    svg = _render_equity_svg(_equity_result(empty=True))

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert "<polyline" not in svg
    assert "<polygon" not in svg


def test_equity_svg_is_overlay_covers_full_train_interval():
    svg = _render_equity_svg(_equity_result())
    overlay = re.search(
        r'<rect x="(?P<x>[0-9.]+)" y="[0-9.]+" width="(?P<width>[0-9.]+)" '
        r'height="[0-9.]+" fill="#1a9c5a33" />',
        svg,
    )

    assert overlay is not None
    assert float(overlay.group("x")) == pytest.approx(300.0)
    assert float(overlay.group("width")) == pytest.approx(480.0)
