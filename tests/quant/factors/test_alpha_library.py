"""Contract tests for the Alpha factor library."""
import numpy as np
import pandas as pd
import pytest

from quant.factors.alpha import (
    ALPHA101,
    ALPHA158,
    ALPHA191,
    AlphaFactor,
    FactorCategory,
    get_expressions,
    registry,
    validate_factors,
)


class TestAlphaLibraryCounts:
    def test_101_count(self):
        assert len(ALPHA101) == 101

    def test_158_count(self):
        assert len(ALPHA158) == 158

    def test_191_count(self):
        assert len(ALPHA191) == 191

    def test_registry_all_versions(self):
        assert len(registry.all("101")) == 101
        assert len(registry.all("158")) == 158
        assert len(registry.all("191")) == 191


class TestAlphaLibraryValidity:
    def test_all_191_parse(self):
        res = validate_factors("191")
        assert res["total"] == 191
        assert res["invalid"] == 0
        assert res["valid"] == 191
        assert res["errors"] == []

    def test_all_101_parse(self):
        res = validate_factors("101")
        assert res["invalid"] == 0

    def test_ids_unique(self):
        ids = [f.id for f in ALPHA191]
        assert len(ids) == len(set(ids))

    def test_ids_sequential(self):
        expected = ["Alpha%03d" % i for i in range(1, 192)]
        assert [f.id for f in ALPHA191] == expected


class TestAlphaCategories:
    def test_all_categories_used(self):
        used = {f.category for f in ALPHA191}
        assert FactorCategory.MOMENTUM in used
        assert FactorCategory.REVERSION in used
        assert FactorCategory.VOLATILITY in used
        assert FactorCategory.LIQUIDITY in used
        assert FactorCategory.MICROSTRUCTURE in used
        assert FactorCategory.ALTERNATIVE in used

    def test_category_stats_sum(self):
        stats = registry.stats()
        assert sum(stats.values()) == 191

    def test_by_category_filter(self):
        mom = registry.by_category(FactorCategory.MOMENTUM)
        assert all(f.category is FactorCategory.MOMENTUM for f in mom)
        assert len(mom) > 0


class TestAlphaFactorObject:
    def test_valid_factor_is_valid(self):
        f = AlphaFactor("T1", "T1", "ts_mean(close, 5)", FactorCategory.MOMENTUM)
        assert f.is_valid is True
        assert f.parsed_expr is not None

    def test_invalid_factor_not_valid(self):
        f = AlphaFactor("T2", "T2", "this is not ( valid", FactorCategory.MOMENTUM)
        assert f.is_valid is False
        assert f.parsed_expr is None

    def test_expression_list_length(self):
        exprs = get_expressions("191")
        assert len(exprs) == 191
        assert all(isinstance(e, str) for e in exprs)


class TestArgmaxArgminEvaluation:
    """Regression test: ts_argmax / ts_argmin must not recurse infinitely."""

    @pytest.fixture()
    def panel(self):
        rng = np.random.default_rng(7)
        dates = pd.date_range("2021-01-01", periods=60, freq="D")
        cols = ["A", "B", "C", "D", "E", "F"]
        close = pd.DataFrame(100 + np.cumsum(rng.normal(0, 1, (60, 6)), axis=0),
                             index=dates, columns=cols)
        return {
            "close": close,
            "volume": pd.DataFrame(np.abs(rng.normal(1e6, 1e5, (60, 6))),
                                   index=dates, columns=cols),
        }

    def test_argmax_evaluates(self, panel):
        from quant.services.advanced_mining import parse_expression
        from quant.services.advanced_mining.expression_evaluator import (
            ExpressionEvaluator,
        )

        ev = ExpressionEvaluator(panel)
        node = parse_expression("ts_argmax(close, 10)")
        out = ev.evaluate(node)
        assert out.shape == panel["close"].shape

    def test_argmin_evaluates(self, panel):
        from quant.services.advanced_mining import parse_expression
        from quant.services.advanced_mining.expression_evaluator import (
            ExpressionEvaluator,
        )

        ev = ExpressionEvaluator(panel)
        node = parse_expression("ts_argmin(close, 10)")
        out = ev.evaluate(node)
        assert out.shape == panel["close"].shape

    def test_alpha001_runs(self, panel):
        from quant.services.advanced_mining import parse_expression
        from quant.services.advanced_mining.expression_evaluator import (
            ExpressionEvaluator,
        )

        ev = ExpressionEvaluator(panel)
        expr = registry.get("Alpha001").expression
        node = parse_expression(expr)
        out = ev.evaluate(node)
        assert out.shape == panel["close"].shape
