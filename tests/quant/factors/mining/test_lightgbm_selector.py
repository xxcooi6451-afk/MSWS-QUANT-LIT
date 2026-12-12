"""Training-fold-only correlation-aware factor selection tests."""

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.lightgbm.selector import CorrelationAwareSelector


def _factors(n=40):
    rng = np.random.default_rng(9)
    signal = rng.normal(size=n)
    return pd.DataFrame({
        "signal": signal,
        "signal_copy": signal * 1.01,
        "independent": rng.normal(size=n),
        "constant": np.ones(n),
    })


def test_selector_keeps_the_stronger_feature_from_a_correlated_pair():
    selector = CorrelationAwareSelector(
        top_k=2, correlation_threshold=0.85, min_periods=10,
    )

    selector.fit(_factors(), {
        "signal": 0.8,
        "signal_copy": 0.7,
        "independent": 0.6,
        "constant": 0.1,
    })

    assert selector.selected_ == ("signal", "independent")
    assert selector.selection_report_.loc["signal_copy", "reason"] == "redundant"
    assert selector.selection_report_.loc["constant", "reason"] == "constant_or_empty"


def test_selector_ties_are_deterministic_and_transform_is_fixed():
    factors = _factors()
    selector = CorrelationAwareSelector(top_k=2, min_periods=10)

    transformed = selector.fit_transform(
        factors, {"independent": 0.5, "signal": 0.5}
    )

    assert list(transformed.columns) == ["independent", "signal"]
    changed_validation = factors.copy()
    changed_validation.iloc[-5:, :] = 1_000
    changed = selector.transform(changed_validation)
    assert selector.selected_ == ("independent", "signal")
    assert list(changed.columns) == list(transformed.columns)


def test_selector_requires_a_nonzero_budget():
    with pytest.raises(ValueError, match="top_k"):
        CorrelationAwareSelector(top_k=0)
