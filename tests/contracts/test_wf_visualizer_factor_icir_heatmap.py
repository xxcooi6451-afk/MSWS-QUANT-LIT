from datetime import date

from quant.backtest.walk_forward_types import WFFoldResult, WFResult, WFWindow
from quant.backtest.wf_visualizer import _render_factor_icir_heatmap


def _factor_result(*, empty: bool = False, no_factors: bool = False) -> WFResult:
    factor_weights = {} if empty or no_factors else {
        "momentum": 0.5,
        "reversal": 0.0,
    }
    folds = [] if empty else [
        WFFoldResult(
            window=WFWindow(
                index=0,
                train_start=date(2024, 1, 1),
                train_end=date(2024, 6, 30),
                test_start=date(2024, 7, 1),
                test_end=date(2024, 12, 31),
                best_params={"factor_weights": factor_weights},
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
        oos_equity=[],
        oos_metrics={},
        aggregated_metrics={},
        deflated_sharpe=0.0,
        n_windows=len(folds),
    )


def test_factor_icir_heatmap_locks_values_labels_colors_and_legend():
    svg = _render_factor_icir_heatmap(_factor_result())

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert "因子 ICIR 热力图（|权重|）" in svg
    assert "momentum" in svg
    assert "reversal" in svg
    assert ">W0<" in svg
    assert ">0.50<" in svg
    assert ">-<" in svg
    assert 'fill="#1aba5a"' in svg
    assert ">0</text>" in svg
    assert ">1</text>" in svg


def test_factor_icir_heatmap_without_factors_returns_empty_chart():
    svg = _render_factor_icir_heatmap(_factor_result(no_factors=True))

    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert "<rect" not in svg
    assert "因子 ICIR 热力图（|权重|）" not in svg
