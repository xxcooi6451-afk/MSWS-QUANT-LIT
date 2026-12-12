"""Tests for microstructure and alternative factor templates."""
import numpy as np
import pandas as pd
import pytest

from quant.factors.alpha import FactorCategory
from quant.factors.alpha.alternative import ALTERNATIVE_FACTORS
from quant.factors.alpha.microstructure import MICROSTRUCTURE_FACTORS


@pytest.fixture()
def panel():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2021-01-01", periods=120, freq="D")
    cols = ["A", "B", "C", "D", "E", "F"]
    rets = rng.normal(0, 0.01, (120, 6))
    close = pd.DataFrame(100 + np.cumsum(rets, axis=0), index=dates, columns=cols)
    return {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.003, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.003, close.shape))),
        "volume": pd.DataFrame(np.abs(rng.normal(1e6, 1e5, close.shape)),
                               index=dates, columns=cols),
    }


class TestMicrostructureTemplates:
    def test_count_at_least_20(self):
        assert len(MICROSTRUCTURE_FACTORS) >= 20

    def test_all_valid(self):
        assert all(f.is_valid for f in MICROSTRUCTURE_FACTORS)

    def test_category(self):
        assert all(f.category is FactorCategory.MICROSTRUCTURE
                   for f in MICROSTRUCTURE_FACTORS)

    def test_unique_ids(self):
        ids = [f.id for f in MICROSTRUCTURE_FACTORS]
        assert len(ids) == len(set(ids))

    def test_evaluates(self, panel):
        from quant.services.advanced_mining.expression_evaluator import (
            ExpressionEvaluator,
        )
        ev = ExpressionEvaluator(panel)
        for f in MICROSTRUCTURE_FACTORS:
            out = ev.evaluate(f.parsed_expr)
            assert out.shape == panel["close"].shape


class TestAlternativeTemplates:
    def test_count_at_least_15(self):
        assert len(ALTERNATIVE_FACTORS) >= 15

    def test_all_valid(self):
        assert all(f.is_valid for f in ALTERNATIVE_FACTORS)

    def test_category(self):
        assert all(f.category is FactorCategory.ALTERNATIVE
                   for f in ALTERNATIVE_FACTORS)

    def test_unique_ids(self):
        ids = [f.id for f in ALTERNATIVE_FACTORS]
        assert len(ids) == len(set(ids))

    def test_evaluates(self, panel):
        from quant.services.advanced_mining.expression_evaluator import (
            ExpressionEvaluator,
        )
        ev = ExpressionEvaluator(panel)
        for f in ALTERNATIVE_FACTORS:
            out = ev.evaluate(f.parsed_expr)
            assert out.shape == panel["close"].shape
