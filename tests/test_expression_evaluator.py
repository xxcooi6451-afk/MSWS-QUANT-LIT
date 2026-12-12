"""Tests for expression evaluator"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.services.advanced_mining.expression_evaluator import ExpressionEvaluator
from quant.services.advanced_mining.expression_tree import parse_expression


class TestExpressionEvaluator:
    """Tests for ExpressionEvaluator"""

    @pytest.fixture
    def panel(self):
        """Create test panel data"""
        dates = pd.date_range("2024-01-01", periods=30, freq="1D")
        symbols = ["A", "B", "C"]

        np.random.seed(42)
        close_data = {}
        volume_data = {}

        for sym in symbols:
            close_data[sym] = np.random.randn(30).cumsum() + 100
            volume_data[sym] = np.abs(np.random.randn(30) * 1e6 + 1e6)

        return {
            "close": pd.DataFrame(close_data, index=dates),
            "volume": pd.DataFrame(volume_data, index=dates),
            "open": pd.DataFrame({s: np.random.randn(30).cumsum() + 101 for s in symbols}, index=dates),
            "high": pd.DataFrame({s: np.random.randn(30).cumsum() + 102 for s in symbols}, index=dates),
            "low": pd.DataFrame({s: np.random.randn(30).cumsum() + 99 for s in symbols}, index=dates),
            "amount": pd.DataFrame({s: np.random.randn(30).cumsum() + 1e8 for s in symbols}, index=dates),
        }

    def test_evaluate_feature(self, panel):
        """Test evaluating a feature node"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("close")
        result = evaluator.evaluate(node)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape
        pd.testing.assert_frame_equal(result, panel["close"])

    def test_evaluate_constant(self, panel):
        """Test evaluating a constant"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("1.5")
        result = evaluator.evaluate(node)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape
        assert (result == 1.5).all().all()

    def test_evaluate_unary_function(self, panel):
        """Test evaluating unary function with window"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("ts_mean(close, 5)")
        result = evaluator.evaluate(node)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape
        assert result.iloc[:4].isna().all().all()
        assert not result.iloc[4].isna().any()

    def test_evaluate_unary_no_window(self, panel):
        """Test evaluating unary function without window"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("ts_log(close)")
        result = evaluator.evaluate(node)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape
        assert not result.isna().all().all()

    def test_evaluate_binary_function(self, panel):
        """Test evaluating binary function"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("ts_corr(close, volume, n=10)")
        result = evaluator.evaluate(node)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape
        assert result.iloc[:9].isna().all().all()

    def test_evaluate_binary_operator(self, panel):
        """Test evaluating binary operator"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("close + volume")
        result = evaluator.evaluate(node)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape
        expected = panel["close"] + panel["volume"]
        pd.testing.assert_frame_equal(result, expected)

    def test_evaluate_complex_expression(self, panel):
        """Test evaluating complex expression"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("ts_mean(close, 10) + ts_std(volume, 10)")
        result = evaluator.evaluate(node)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape

    def test_evaluate_from_string(self, panel):
        """Test evaluate_from_string method"""
        evaluator = ExpressionEvaluator(panel)
        result = evaluator.evaluate_from_string("ts_mean(close, 5)")

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape

    def test_evaluate_division(self, panel):
        """Test division operator"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("close / volume")
        result = evaluator.evaluate(node)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == panel["close"].shape

    def test_invalid_feature(self, panel):
        """Test invalid feature raises error"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("invalid_feature")
        with pytest.raises(ValueError, match="Feature invalid_feature not in panel"):
            evaluator.evaluate(node)

    def test_invalid_function(self, panel):
        """Test invalid function raises error"""
        evaluator = ExpressionEvaluator(panel)
        node = parse_expression("invalid_func(close, 5)")
        with pytest.raises(ValueError, match="Unknown function"):
            evaluator.evaluate(node)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
