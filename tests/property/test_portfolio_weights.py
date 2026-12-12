"""Plan 2.5: Hypothesis properties for portfolio construction and optimization.

Invariants that must hold for *any* valid input:

* ``build_targets`` returns non-negative whole lots whose cost never exceeds cash;
* the constrained optimizer returns weights that sum to one and respect bounds;
* the score constructors return a normalized, non-negative weight vector.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis", reason="pip install hypothesis")

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from quant.portfolio.optimizer import OptimizationConfig, optimize_weights
from quant.portfolio.target_position import build_targets
from quant.selection.constructor import TopNConstructor, WeightedConstructor

_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def _normalised_weights(draw, n: int) -> dict[str, float]:
    raw = [draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False)) for _ in range(n)]
    total = sum(raw) or 1.0
    return {f"S{i}": value / total for i, value in enumerate(raw)}


@given(
    n=st.integers(min_value=1, max_value=6),
    cash=st.floats(min_value=1_000.0, max_value=1_000_000.0, allow_nan=False),
    lot_size=st.sampled_from((1, 100)),
    data=st.data(),
)
@_SETTINGS
def test_build_targets_returns_whole_lots_within_cash(n, cash, lot_size, data):
    weights = _normalised_weights(data.draw, n)
    prices = {
        f"S{i}": float(data.draw(st.floats(min_value=1.0, max_value=200.0, allow_nan=False)))
        for i in range(n)
    }

    targets = build_targets(weights, prices, cash, lot_size=lot_size)

    assert set(targets) == set(weights)
    for qty in targets.values():
        assert qty >= 0
        assert qty % lot_size == 0
    spent = sum(qty * prices[symbol] for symbol, qty in targets.items())
    assert spent <= cash + 1e-6


@given(
    n=st.integers(min_value=2, max_value=6),
    data=st.data(),
)
@_SETTINGS
def test_optimizer_weights_sum_to_one_and_respect_bounds(n, data):
    symbols = [f"S{i}" for i in range(n)]
    expected_returns = {
        symbol: float(
            data.draw(st.floats(min_value=-0.05, max_value=0.15, allow_nan=False))
        )
        for symbol in symbols
    }
    # A valid PSD covariance: B Bᵀ + ridge.
    factor_loadings = np.array(
        [
            [data.draw(st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)) for _ in range(n)]
            for _ in range(n)
        ]
    )
    covariance = factor_loadings @ factor_loadings.T + np.eye(n) * 1e-4
    cov_frame = pd.DataFrame(covariance, index=symbols, columns=symbols)

    result = optimize_weights(
        expected_returns,
        cov_frame,
        config=OptimizationConfig(max_weight=1.0, min_weight=0.0),
    )

    assert result.status == "optimal", result.message
    assert result.feasible
    weights = np.array([result.weights[s] for s in symbols])
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (weights >= -1e-9).all()
    assert (weights <= 1.0 + 1e-9).all()


@given(
    scores=st.dictionaries(
        keys=st.text(alphabet="ABCDEF", min_size=1, max_size=3),
        values=st.floats(min_value=0.01, max_value=100.0, allow_nan=False),
        min_size=1,
        max_size=12,
    ),
    top_n=st.integers(min_value=1, max_value=12),
)
@_SETTINGS
def test_topn_constructor_produces_normalised_non_negative_weights(scores, top_n):
    weights = TopNConstructor(top_n=top_n, max_weight=1.0).build(scores)

    assert weights
    assert len(weights) <= min(top_n, len(scores))
    assert all(value >= 0 for value in weights.values())
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)


@given(
    scores=st.dictionaries(
        keys=st.text(alphabet="ABCDEF", min_size=1, max_size=3),
        values=st.floats(min_value=0.01, max_value=100.0, allow_nan=False),
        min_size=1,
        max_size=12,
    )
)
@_SETTINGS
def test_weighted_constructor_produces_normalised_weights(scores):
    weights = WeightedConstructor(max_weight=1.0).build(scores)
    if not weights:
        return  # degenerate inputs may legitimately yield nothing
    assert all(value >= 0 for value in weights.values())
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
