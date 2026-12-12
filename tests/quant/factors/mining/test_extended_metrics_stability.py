"""Regression tests for deterministic legacy parameter sensitivity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.extended_metrics import analyze_stability_robustness


def _panels():
    rng = np.random.default_rng(31)
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    assets = [f"S{index:02d}" for index in range(12)]
    values = rng.normal(size=(len(dates), len(assets)))
    factor = pd.DataFrame(values, index=dates, columns=assets)
    forward = pd.DataFrame(
        values * 0.01 + rng.normal(0, 0.001, values.shape),
        index=dates,
        columns=assets,
    )
    return factor, forward


def test_legacy_param_sensitivity_recomputes_ic_change_deterministically():
    factor, forward = _panels()
    evaluated = []

    def evaluator(param_name, value):
        assert param_name == "window"
        evaluated.append(value)
        return factor if value == 1 else -factor

    result = analyze_stability_robustness(
        factor,
        forward,
        param_grid={"window": [1, 2]},
        param_evaluator=evaluator,
    )
    repeated = analyze_stability_robustness(
        factor,
        forward,
        param_grid={"window": [1, 2]},
        param_evaluator=evaluator,
    )

    assert evaluated == [1, 2, 1, 2]
    baseline_ic = factor.mean().corr(forward.mean(), method="spearman")
    assert result.param_sensitivity == pytest.approx(min(1.0, abs(baseline_ic)))
    assert repeated.param_sensitivity == result.param_sensitivity
    assert repeated.robustness_score == result.robustness_score


def test_legacy_param_sensitivity_is_zero_for_rank_preserving_changes():
    factor, forward = _panels()

    result = analyze_stability_robustness(
        factor,
        forward,
        param_grid={"window": [1, 2, 4]},
        param_evaluator=lambda _name, value: factor * value,
    )

    assert result.param_sensitivity == 0.0


def test_legacy_param_sensitivity_requires_evaluator():
    factor, forward = _panels()

    with pytest.raises(ValueError, match="param_evaluator"):
        analyze_stability_robustness(factor, forward, param_grid={"window": [1, 2]})


def test_legacy_param_sensitivity_rejects_invalid_evaluator_output():
    factor, forward = _panels()

    with pytest.raises(TypeError, match="window=2"):
        analyze_stability_robustness(
            factor,
            forward,
            param_grid={"window": [2]},
            param_evaluator=lambda _name, _value: None,
        )
