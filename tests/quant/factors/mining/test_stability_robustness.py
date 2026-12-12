"""Regression tests for GPv2 IC stability calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.gp_v2.extended_eval.stability_robustness import (
    StabilityRobustnessConfig,
    _analyze_ic_stability,
    _rolling_icir_stats,
    _split_icir_stats,
    analyze_stability_robustness,
)


def test_ic_stability_matches_component_calculations():
    values = np.sin(np.arange(120) / 7) * 0.1 + 0.02
    daily_ics = pd.Series(values)
    config = StabilityRobustnessConfig(rolling_window=20, min_periods=20)

    result = _analyze_ic_stability(
        daily_ics,
        pd.DataFrame(),
        pd.DataFrame(),
        config,
    )

    rolling_mean, rolling_std = _rolling_icir_stats(values, 20)
    train, valid, test, oos = _split_icir_stats(values)
    assert result.ic_mean == pytest.approx(np.mean(values))
    assert result.rolling_icir_mean == pytest.approx(rolling_mean)
    assert result.rolling_icir_std == pytest.approx(rolling_std)
    assert result.train_icir == pytest.approx(train)
    assert result.valid_icir == pytest.approx(valid)
    assert result.test_icir == pytest.approx(test)
    assert result.oos_ratio == pytest.approx(oos)
    assert result.to_dict()["regime_icir"] == {}


def test_stability_robustness_runs_end_to_end():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=45, freq="D")
    assets = [f"S{index:02d}" for index in range(12)]
    values = rng.normal(size=(len(dates), len(assets)))
    factor = pd.DataFrame(values, index=dates, columns=assets)
    forward = pd.DataFrame(
        values * 0.01 + rng.normal(0, 0.001, values.shape),
        index=dates,
        columns=assets,
    )

    result = analyze_stability_robustness(factor, forward, factor_name="probe")

    assert result.factor_name == "probe"
    assert result.param_sensitivity == []
    assert result.regime_stability_score == 0.5
    assert result.to_dict()["ic_stability"]["ic_mean"] == pytest.approx(
        result.ic_stability.ic_mean
    )


def test_ic_stability_ignores_missing_values_consistently():
    values = np.linspace(-0.04, 0.08, 25)
    daily_ics = pd.Series(values).mask(np.arange(values.size) % 6 == 0)
    config = StabilityRobustnessConfig(rolling_window=5, min_periods=20)

    result = _analyze_ic_stability(
        daily_ics,
        pd.DataFrame(),
        pd.DataFrame(),
        config,
    )

    valid = daily_ics.dropna().to_numpy()
    assert len(valid) == config.min_periods
    assert result.ic_mean == pytest.approx(np.mean(valid))
    assert result.ic_std == pytest.approx(np.std(valid, ddof=1))
    assert np.isfinite(result.ic_mean)
    assert np.isfinite(result.ic_std)


def test_ic_stability_short_sample_fails_closed():
    daily_ics = pd.Series([0.02, np.nan] * 10)
    config = StabilityRobustnessConfig(min_periods=20)

    result = _analyze_ic_stability(
        daily_ics,
        pd.DataFrame(),
        pd.DataFrame(),
        config,
    )

    assert result.ic_mean == 0
    assert result.ic_std == 0
    assert result.rolling_icir_mean == 0
    assert result.oos_ratio == 0
    assert result.stability_score == 0


def _sensitivity_panels():
    rng = np.random.default_rng(23)
    dates = pd.date_range("2024-01-01", periods=45, freq="D")
    assets = [f"S{index:02d}" for index in range(12)]
    values = rng.normal(size=(len(dates), len(assets)))
    factor = pd.DataFrame(values, index=dates, columns=assets)
    forward = pd.DataFrame(
        values * 0.01 + rng.normal(0, 0.001, values.shape),
        index=dates,
        columns=assets,
    )
    return factor, forward


def test_param_sensitivity_recomputes_factor_deterministically():
    factor, forward = _sensitivity_panels()
    baseline = analyze_stability_robustness(factor, forward)
    evaluated = []

    def evaluator(param_name, value):
        assert param_name == "window"
        evaluated.append(value)
        return factor if value == 1.0 else -factor

    result = analyze_stability_robustness(
        factor,
        forward,
        param_values={"window": [1.0, 2.0]},
        param_evaluator=evaluator,
    )
    repeated = analyze_stability_robustness(
        factor,
        forward,
        param_values={"window": [1.0, 2.0]},
        param_evaluator=evaluator,
    )

    sensitivity = result.param_sensitivity[0]
    expected_icir = baseline.ic_stability.icir
    assert evaluated == [1.0, 2.0, 1.0, 2.0]
    assert sensitivity.icir_curve[0][1] == pytest.approx(expected_icir)
    assert sensitivity.icir_curve[1][1] == pytest.approx(-expected_icir)
    assert sensitivity.best_param == 1.0
    assert sensitivity.worst_param == 2.0
    assert repeated.param_sensitivity[0].icir_curve == sensitivity.icir_curve


def test_param_sensitivity_requires_real_evaluator():
    factor, forward = _sensitivity_panels()

    with pytest.raises(ValueError, match="param_evaluator"):
        analyze_stability_robustness(
            factor,
            forward,
            param_values={"window": [5, 10]},
        )


def test_param_sensitivity_rejects_invalid_evaluator_output():
    factor, forward = _sensitivity_panels()

    with pytest.raises(TypeError, match="window=5"):
        analyze_stability_robustness(
            factor,
            forward,
            param_values={"window": [5]},
            param_evaluator=lambda _name, _value: "not a factor panel",
        )
