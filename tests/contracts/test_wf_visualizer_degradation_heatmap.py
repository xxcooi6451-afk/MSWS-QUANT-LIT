from datetime import date

from quant.backtest.walk_forward_types import WFFoldResult, WFResult, WFWindow
from quant.backtest.wf_visualizer import _render_degradation_heatmap


def _heatmap_result(*, empty: bool = False) -> WFResult:
    folds = [] if empty else [
        WFFoldResult(
            window=WFWindow(
                index=0,
                train_start=date(2024, 1, 1),
                train_end=date(2024, 6, 30),
                test_start=date(2024, 7, 1),
                test_end=date(2024, 12, 31),
            ),
            is_metrics={"sharpe": 2.0, "total_return": 0.1, "win_rate": 0.0},
            oos_metrics={"sharpe": 1.0, "total_return": 0.2, "win_rate": 0.6},
            is_run={},
            oos_run={},
        )
    ]
    return WFResult(
        config={},
        folds=folds,
        oos_equity=[],
        oos_metrics={},
        aggregated_metrics={},
        deflated_sharpe=0.0,
        n_windows=len(folds),
    )


def test_degradation_heatmap_locks_values_labels_colors_and_legend():
    svg = _render_degradation_heatmap(_heatmap_result())

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert "IS→OOS 退化比热力图" in svg
    assert "Sharpe" in svg
    assert "收益率" in svg
    assert "胜率" in svg
    assert ">W0<" in svg
    assert ">0.50<" in svg
    assert 'fill="#794e2d"' in svg
    assert ">0</text>" in svg
    assert ">1</text>" in svg


def test_degradation_heatmap_empty_result_returns_valid_empty_chart():
    svg = _render_degradation_heatmap(_heatmap_result(empty=True))

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert "<rect" not in svg
    assert "IS→OOS 退化比热力图" not in svg
