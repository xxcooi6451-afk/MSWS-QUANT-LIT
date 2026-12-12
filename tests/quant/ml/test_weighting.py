"""Risk-model position weighting for the ML selection strategy (plan 4.2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.ml.strategy import MLSelectionConfig, MLSelectionStrategy, create_ml_strategy

UNIVERSE = ["LOW", "MID", "HIGH", "HIGH2"]
SCORES = {"LOW": 1.0, "MID": 0.9, "HIGH": 0.8, "HIGH2": 0.7}


def _returns(n_days: int = 240, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    return pd.DataFrame(
        {
            "LOW": rng.normal(0.0002, 0.004, n_days),
            "MID": rng.normal(0.0002, 0.010, n_days),
            "HIGH": rng.normal(0.0002, 0.030, n_days),
            "HIGH2": rng.normal(0.0002, 0.035, n_days),
        },
        index=dates,
    )


def _strategy(weighting: str, **overrides) -> MLSelectionStrategy:
    params: dict = {"top_n": 4, "max_weight": 0.6}
    params.update(overrides)
    config = MLSelectionConfig(
        factor_ids=["mom_20"],
        weighting=weighting,
        **params,
    )
    return MLSelectionStrategy(config)


def _assert_valid(weights: dict[str, float]) -> None:
    assert weights
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(w > 0 for w in weights.values())


def test_equal_weighting_is_the_default():
    strategy = _strategy("equal")
    weights = strategy._select_weights(SCORES, UNIVERSE, returns_window=_returns())
    _assert_valid(weights)
    assert all(w == pytest.approx(0.25, abs=1e-6) for w in weights.values())


@pytest.mark.parametrize("method", ["risk_parity", "min_variance"])
def test_covariance_weighting_favours_low_volatility(method):
    strategy = _strategy(method)
    weights = strategy._select_weights(SCORES, UNIVERSE, returns_window=_returns())
    _assert_valid(weights)
    assert weights["LOW"] > weights["HIGH"]
    assert weights["LOW"] > weights["HIGH2"]
    assert all(w <= 0.6 + 1e-9 for w in weights.values())


@pytest.mark.parametrize("method", ["risk_parity", "min_variance"])
def test_covariance_weighting_falls_back_without_history(method):
    strategy = _strategy(method)
    fallback = strategy._select_weights(SCORES, UNIVERSE, returns_window=None)
    _assert_valid(fallback)
    assert all(w == pytest.approx(0.25, abs=1e-6) for w in fallback.values())


def test_short_history_falls_back_to_equal():
    strategy = _strategy("risk_parity")
    weights = strategy._select_weights(
        SCORES, UNIVERSE, returns_window=_returns(n_days=5)
    )
    assert all(w == pytest.approx(0.25, abs=1e-6) for w in weights.values())


def test_max_weight_cap_is_enforced_when_feasible():
    rng = np.random.default_rng(7)
    n = 240
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    returns = pd.DataFrame(
        {
            "LOW": rng.normal(0.0002, 1e-5, n),
            "MID": rng.normal(0.0002, 0.05, n),
            "HIGH": rng.normal(0.0002, 0.05, n),
        },
        index=dates,
    )
    strategy = _strategy("min_variance", top_n=3, max_weight=0.5)
    weights = strategy._select_weights(
        {"LOW": 1.0, "MID": 0.9, "HIGH": 0.8}, ["LOW", "MID", "HIGH"], returns_window=returns
    )
    _assert_valid(weights)
    assert all(w <= 0.5 + 1e-9 for w in weights.values())
    assert weights["LOW"] == pytest.approx(0.5, abs=1e-6)


def test_infeasible_cap_keeps_normalized_equal_weights():
    strategy = _strategy("equal", top_n=4, max_weight=0.1)
    weights = strategy._select_weights(SCORES, UNIVERSE)
    _assert_valid(weights)
    assert all(w == pytest.approx(0.25, abs=1e-6) for w in weights.values())


def test_long_only_filters_negative_scores():
    strategy = _strategy("equal")
    weights = strategy._select_weights(
        {"A": 1.0, "B": -1.0, "C": 0.5}, ["A", "B", "C"]
    )
    assert set(weights) == {"A", "C"}
    _assert_valid(weights)


# -- end to end --------------------------------------------------------------


def _panel(n_days: int = 320, n_symbols: int = 6, seed: int = 41):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    syms = [f"S{i:02d}" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 + rng.normal(0, 1, (n_days, n_symbols)).cumsum(axis=0),
        index=dates,
        columns=syms,
    ).abs() + 10
    panel = {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.005, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.005, close.shape))),
        "volume": pd.DataFrame(
            rng.integers(1_000_000, 10_000_000, close.shape), index=dates, columns=syms
        ),
    }
    panel["amount"] = panel["close"] * panel["volume"]
    return syms, panel, close


def test_risk_parity_strategy_keeps_engine_contract():
    syms, panel, close = _panel()
    strat = create_ml_strategy(
        factor_ids=["mom_20", "vol_20"],
        model_name="ridge",
        horizon=5,
        train_window_bars=200,
        purge_bars=5,
        rebalance_freq="M",
        top_n=4,
        max_weight=0.5,
        weighting="risk_parity",
    )
    targets = strat.generate_targets(syms, panel, close)
    assert set(targets) == set(syms)
    for symbol in syms:
        assert len(targets[symbol]) == len(close.index)
        assert all(q >= 0 and q % 100 == 0 for q in targets[symbol])
