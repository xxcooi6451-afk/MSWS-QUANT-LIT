"""Constrained mean-variance optimizer (plan 6.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.portfolio.optimizer import OptimizationConfig, optimize_weights

SYMBOLS = ("A", "B", "C", "D")
VOLS = {"A": 0.20, "B": 0.15, "C": 0.10, "D": 0.05}


def _expected_returns() -> pd.Series:
    return pd.Series({"A": 0.12, "B": 0.08, "C": 0.05, "D": 0.03})


def _covariance() -> pd.DataFrame:
    corr = np.full((len(SYMBOLS), len(SYMBOLS)), 0.2)
    np.fill_diagonal(corr, 1.0)
    vols = np.array([VOLS[s] for s in SYMBOLS])
    cov = np.outer(vols, vols) * corr
    return pd.DataFrame(cov, index=list(SYMBOLS), columns=list(SYMBOLS))


def test_optimal_solution_respects_bounds_and_sums_to_one():
    result = optimize_weights(
        _expected_returns(), _covariance(), config=OptimizationConfig(max_weight=0.5)
    )
    assert result.status == "optimal", result.message
    assert result.feasible
    assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(w <= 0.5 + 1e-6 for w in result.weights.values())
    assert all(w >= -1e-9 for w in result.weights.values())
    # higher expected return / lower risk should not get the smallest weight
    assert result.weights["A"] > result.weights["D"]
    assert result.volatility > 0 and result.sharpe != 0
    assert set(result.constraint_report) == {
        "sum_to_one",
        "bounds",
        "sector_caps",
        "turnover_limit",
        "long_only",
    }


def test_sector_caps_are_enforced():
    sector_map = {"A": "tech", "B": "tech", "C": "fin", "D": "fin"}
    result = optimize_weights(
        _expected_returns(),
        _covariance(),
        config=OptimizationConfig(max_weight=0.5, sector_caps={"tech": 0.3}),
        sector_map=sector_map,
    )
    assert result.status == "optimal", result.message
    tech_exposure = result.weights["A"] + result.weights["B"]
    assert tech_exposure <= 0.3 + 1e-6
    assert result.constraint_report["sector_caps"] is True


def test_turnover_limit_is_enforced():
    previous = {"A": 0.3, "B": 0.3, "C": 0.2, "D": 0.2}
    result = optimize_weights(
        _expected_returns(),
        _covariance(),
        config=OptimizationConfig(max_weight=0.5, turnover_limit=0.4),
        current_weights=previous,
    )
    assert result.status == "optimal", result.message
    assert result.turnover <= 0.4 + 1e-6
    assert result.constraint_report["turnover_limit"] is True


def test_transaction_cost_reduces_turnover():
    previous = {"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.1}
    free = optimize_weights(
        _expected_returns(),
        _covariance(),
        config=OptimizationConfig(max_weight=0.6, transaction_cost_bps=0.0),
        current_weights=previous,
    )
    costly = optimize_weights(
        _expected_returns(),
        _covariance(),
        config=OptimizationConfig(max_weight=0.6, transaction_cost_bps=500.0),
        current_weights=previous,
    )
    assert free.status == "optimal" and costly.status == "optimal"
    assert costly.turnover <= free.turnover + 1e-6
    assert costly.transaction_cost == pytest.approx(costly.turnover * 0.05, rel=1e-6)


def test_infeasible_bounds_fall_back_with_reason():
    result = optimize_weights(
        _expected_returns(), _covariance(), config=OptimizationConfig(max_weight=0.2)
    )
    assert result.status == "fallback"
    assert "infeasible" in result.message
    assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-6)
    # With 4 assets and a 0.2 cap there is no feasible all-capped solution, so
    # the fallback keeps weights summing to 1 and *reports* the violation.
    assert result.constraint_report["bounds"] is False
    assert result.feasible is False


def test_equal_weight_fallback_option():
    result = optimize_weights(
        _expected_returns(),
        _covariance(),
        config=OptimizationConfig(max_weight=0.2, fallback="equal"),
    )
    assert result.status == "fallback"
    assert result.weights == pytest.approx(dict.fromkeys(SYMBOLS, 0.25))


def test_missing_expected_returns_raise():
    partial = pd.Series({"A": 0.12})
    with pytest.raises(ValueError):
        optimize_weights(partial, _covariance())


def test_result_serialisation_contains_constraints():
    result = optimize_weights(
        _expected_returns(), _covariance(), config=OptimizationConfig(max_weight=0.5)
    )
    payload = result.to_dict()
    assert payload["status"] == "optimal"
    assert payload["feasible"] is True
    assert set(payload["weights"]) == set(SYMBOLS)
    assert payload["constraint_report"]["sum_to_one"] is True


STYLE_EXPOSURES = {
    "A": {"size": 1.0},
    "B": {"size": 0.5},
    "C": {"size": -0.5},
    "D": {"size": -1.0},
}


def _net_style_exposure(weights, loadings, style="size"):
    return sum(w * loadings.get(sym, {}).get(style, 0.0) for sym, w in weights.items())


def test_style_only_reported_when_configured():
    plain = optimize_weights(
        _expected_returns(), _covariance(), config=OptimizationConfig(max_weight=0.5)
    )
    assert not any(key.startswith("style:") for key in plain.constraint_report)


def test_style_neutral_cap_is_enforced():
    result = optimize_weights(
        _expected_returns(),
        _covariance(),
        config=OptimizationConfig(
            max_weight=0.5,
            style_exposures=STYLE_EXPOSURES,
            style_limits={"size": 0.2},
        ),
    )
    assert result.status == "optimal", result.message
    assert result.feasible
    exposure = _net_style_exposure(result.weights, STYLE_EXPOSURES)
    assert abs(exposure) <= 0.2 + 1e-6
    assert result.constraint_report["style:size"] is True


def test_infeasible_style_cap_reports_violation():
    # Every name loads +1 on "risk", and weights sum to 1, so any cap < 1 is
    # impossible; the optimizer must fall back and report the violation rather
    # than claim success.
    all_load = dict.fromkeys(SYMBOLS, {"risk": 1.0})
    result = optimize_weights(
        _expected_returns(),
        _covariance(),
        config=OptimizationConfig(
            max_weight=0.5, style_exposures=all_load, style_limits={"risk": 0.01}
        ),
    )
    assert result.status == "fallback"
    assert result.constraint_report["style:risk"] is False
    assert result.feasible is False
    assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-6)
