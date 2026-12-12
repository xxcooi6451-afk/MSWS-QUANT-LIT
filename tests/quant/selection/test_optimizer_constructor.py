"""Optimizer wired into the selection pipeline (plan 6.3 leftover)."""
import numpy as np
import pandas as pd
import pytest

from quant.selection import (
    OptimizerConstructor,
    SelectorConfig,
    StockSelector,
    create_constructor,
    create_selector,
)

SYMBOLS = ("A", "B", "C", "D")
VOLS = {"A": 0.20, "B": 0.15, "C": 0.10, "D": 0.05}


def _scores() -> dict[str, float]:
    return {"A": 0.12, "B": 0.08, "C": 0.05, "D": 0.03}


def _covariance() -> pd.DataFrame:
    corr = np.full((len(SYMBOLS), len(SYMBOLS)), 0.2)
    np.fill_diagonal(corr, 1.0)
    vols = np.array([VOLS[s] for s in SYMBOLS])
    cov = np.outer(vols, vols) * corr
    return pd.DataFrame(cov, index=list(SYMBOLS), columns=list(SYMBOLS))


def test_factory_builds_optimizer_constructor():
    constructor = create_constructor("optimizer", top_n=4, max_weight=0.5)
    assert isinstance(constructor, OptimizerConstructor)


def test_build_returns_feasible_weights_and_keeps_result():
    constructor = OptimizerConstructor(top_n=4, max_weight=0.5, min_weight=0.0)
    weights = constructor.build(_scores(), covariance=_covariance())
    assert set(weights) == set(SYMBOLS)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(w <= 0.5 + 1e-6 for w in weights.values())
    assert constructor.last_result is not None
    assert constructor.last_result.status == "optimal"
    assert constructor.last_result.feasible is True


def test_build_requires_covariance():
    constructor = OptimizerConstructor(top_n=4, max_weight=0.5)
    with pytest.raises(ValueError):
        constructor.build(_scores())
    with pytest.raises(ValueError):
        constructor.build(_scores(), covariance=pd.DataFrame())


def test_build_honours_sector_caps():
    constructor = OptimizerConstructor(
        top_n=4, max_weight=0.5, sector_caps={"tech": 0.3}
    )
    weights = constructor.build(
        _scores(),
        covariance=_covariance(),
        sector_map={"A": "tech", "B": "tech", "C": "fin", "D": "fin"},
    )
    assert weights["A"] + weights["B"] <= 0.3 + 1e-6
    assert constructor.last_result.constraint_report["sector_caps"] is True


def test_build_honours_style_neutrality():
    constructor = OptimizerConstructor(
        top_n=4,
        max_weight=0.5,
        style_exposures={
            "A": {"size": 1.0},
            "B": {"size": 0.5},
            "C": {"size": -0.5},
            "D": {"size": -1.0},
        },
        style_limits={"size": 0.2},
    )
    weights = constructor.build(_scores(), covariance=_covariance())
    exposure = (
        weights["A"] * 1.0
        + weights["B"] * 0.5
        + weights["C"] * -0.5
        + weights["D"] * -1.0
    )
    assert abs(exposure) <= 0.2 + 1e-6
    assert constructor.last_result.constraint_report["style:size"] is True


def test_build_rejects_missing_expected_return_symbol():
    constructor = OptimizerConstructor(top_n=4, max_weight=0.5)
    with pytest.raises(ValueError):
        constructor.build(
            _scores(), covariance=_covariance(), expected_returns={"A": 0.1}
        )


def test_selector_uses_configured_constructor_method():
    selector = create_selector(constructor_method="optimizer", top_n=4, max_weight=0.5)
    assert isinstance(selector.constructor, OptimizerConstructor)


class _SpyConstructor:
    def __init__(self):
        self.received: dict | None = None

    def build(self, scores, **kwargs):
        self.received = {"scores": dict(scores), **kwargs}
        return {"A": 1.0}


def test_select_forwards_covariance_to_constructor():
    selector = StockSelector(SelectorConfig(constructor_method="optimizer", top_n=4))
    spy = _SpyConstructor()
    selector.constructor = spy
    cov = _covariance()

    result = selector.select(
        universe=list(SYMBOLS),
        panel={},
        covariance=cov,
        expected_returns=_scores(),
        current_weights={"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
    )
    assert spy.received is not None
    assert spy.received["covariance"] is cov
    assert spy.received["expected_returns"] == _scores()
    assert spy.received["current_weights"] == {
        "A": 0.25,
        "B": 0.25,
        "C": 0.25,
        "D": 0.25,
    }
    assert result.targets == {"A": 1.0}
    assert result.metadata["constructor"] == "optimizer"
