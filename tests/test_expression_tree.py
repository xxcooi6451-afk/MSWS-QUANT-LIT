"""Tests for expression tree parser"""
from __future__ import annotations

import pytest

from quant.services.advanced_mining.expression_tree import (
    GRAMMAR,
    ExpressionGenerator,
    ExprNode,
    NodeType,
    parse_expression,
)


class TestExprNode:
    """Tests for ExprNode"""

    def test_feature_node(self):
        """Test feature node creation"""
        node = ExprNode(NodeType.FEATURE, "close")
        assert node.node_type == NodeType.FEATURE
        assert node.value == "close"
        assert node.children == ()
        assert str(node) == "close"

    def test_constant_node(self):
        """Test constant node creation"""
        node = ExprNode(NodeType.CONSTANT, "1.5")
        assert node.node_type == NodeType.CONSTANT
        assert node.value == "1.5"
        assert str(node) == "1.5"

    def test_unary_function_node(self):
        """Test unary function node"""
        child = ExprNode(NodeType.FEATURE, "close")
        node = ExprNode(NodeType.FUNCTION, "ts_mean", (child,), window=20)
        assert node.node_type == NodeType.FUNCTION
        assert node.value == "ts_mean"
        assert len(node.children) == 1
        assert node.window == 20
        assert str(node) == "ts_mean(close, n=20)"

    def test_binary_function_node(self):
        """Test binary function node"""
        left = ExprNode(NodeType.FEATURE, "close")
        right = ExprNode(NodeType.FEATURE, "volume")
        node = ExprNode(NodeType.FUNCTION, "ts_corr", (left, right), window=10)
        assert node.node_type == NodeType.FUNCTION
        assert node.value == "ts_corr"
        assert len(node.children) == 2
        assert node.window == 10
        assert str(node) == "ts_corr(close, volume, n=10)"

    def test_operator_node(self):
        """Test operator node"""
        left = ExprNode(NodeType.FEATURE, "close")
        right = ExprNode(NodeType.FEATURE, "volume")
        node = ExprNode(NodeType.OPERATOR, "+", (left, right))
        assert node.node_type == NodeType.OPERATOR
        assert node.value == "+"
        assert str(node) == "(close + volume)"

    def test_node_depth_and_count(self):
        """Test depth and node count"""
        # Simple node
        node = ExprNode(NodeType.FEATURE, "close")
        assert node.depth() == 1
        assert node.node_count() == 1

        # Nested: ts_mean(close, 20)
        child = ExprNode(NodeType.FEATURE, "close")
        node = ExprNode(NodeType.FUNCTION, "ts_mean", (child,), window=20)
        assert node.depth() == 2
        assert node.node_count() == 2

        # Complex: (close + volume) * 2
        left = ExprNode(NodeType.FEATURE, "close")
        right = ExprNode(NodeType.FEATURE, "volume")
        add = ExprNode(NodeType.OPERATOR, "+", (left, right))
        const = ExprNode(NodeType.CONSTANT, "2")
        mul = ExprNode(NodeType.OPERATOR, "*", (add, const))
        assert mul.depth() == 3
        assert mul.node_count() == 5


class TestParseExpression:
    """Tests for parse_expression function"""

    def test_simple_feature(self):
        """Test parsing simple feature"""
        node = parse_expression("close")
        assert node.node_type == NodeType.FEATURE
        assert node.value == "close"

    def test_constant(self):
        """Test parsing constant"""
        node = parse_expression("1.5")
        assert node.node_type == NodeType.CONSTANT
        assert node.value == "1.5"

    def test_unary_function_positional(self):
        """Test unary function with positional window"""
        node = parse_expression("ts_mean(close, 20)")
        assert node.node_type == NodeType.FUNCTION
        assert node.value == "ts_mean"
        assert node.window == 20
        assert len(node.children) == 1
        assert node.children[0].value == "close"

    def test_unary_function_keyword(self):
        """Test unary function with keyword window"""
        node = parse_expression("ts_mean(close, n=20)")
        assert node.node_type == NodeType.FUNCTION
        assert node.value == "ts_mean"
        assert node.window == 20

    def test_unary_no_window(self):
        """Test unary function without window"""
        node = parse_expression("ts_log(close)")
        assert node.node_type == NodeType.FUNCTION
        assert node.value == "ts_log"
        assert node.window is None

    def test_binary_function(self):
        """Test binary function"""
        node = parse_expression("ts_corr(close, volume, n=10)")
        assert node.node_type == NodeType.FUNCTION
        assert node.value == "ts_corr"
        assert node.window == 10
        assert len(node.children) == 2

    def test_binary_operations(self):
        """Test binary operations"""
        node = parse_expression("close + volume")
        assert node.node_type == NodeType.OPERATOR
        assert node.value == "+"

        node = parse_expression("close - volume")
        assert node.value == "-"

        node = parse_expression("close * volume")
        assert node.value == "*"

        node = parse_expression("close / volume")
        assert node.value == "/"

    def test_complex_expression(self):
        """Test complex nested expression"""
        node = parse_expression("ts_mean(close, n=20) + ts_std(volume, 10)")
        assert node.node_type == NodeType.OPERATOR
        assert node.value == "+"
        assert len(node.children) == 2

    def test_parentheses(self):
        """Test parentheses grouping"""
        node = parse_expression("(close + volume) * 2")
        assert node.node_type == NodeType.OPERATOR
        assert node.value == "*"
        assert len(node.children) == 2
        assert node.children[0].value == "+"

    def test_nested_functions(self):
        """Test nested function calls"""
        node = parse_expression("ts_max(ts_rank(close, 10), 20)")
        assert node.node_type == NodeType.FUNCTION
        assert node.value == "ts_max"
        assert node.window == 20
        assert len(node.children) == 1
        assert node.children[0].value == "ts_rank"

    def test_ts_corr_with_keyword(self):
        """Test ts_corr with keyword argument"""
        node = parse_expression("ts_corr(close, volume, n=10)")
        assert node.value == "ts_corr"
        assert node.window == 10
        assert len(node.children) == 2


class TestExpressionGenerator:
    """Tests for ExpressionGenerator"""

    def test_generate(self):
        """Test random expression generation"""
        gen = ExpressionGenerator(max_depth=3, max_nodes=10)
        node = gen.generate()
        assert isinstance(node, ExprNode)
        assert node.depth() <= 3
        assert node.node_count() <= 10

    def test_mutate(self):
        """Test mutation"""
        gen = ExpressionGenerator(max_depth=3, max_nodes=10)
        node = gen.generate()
        mutated = gen.mutate(node, mutation_rate=1.0)
        # With mutation_rate=1.0, should generate completely new tree
        assert isinstance(mutated, ExprNode)

    def test_crossover(self):
        """Test crossover"""
        gen = ExpressionGenerator(max_depth=3, max_nodes=10)
        parent1 = gen.generate()
        parent2 = gen.generate()
        child = gen.crossover(parent1, parent2)
        assert isinstance(child, ExprNode)


class TestGRAMMAR:
    """Tests for GRAMMAR definition"""

    def test_grammar_structure(self):
        """Test GRAMMAR has required keys"""
        assert "features" in GRAMMAR
        assert "unary_functions" in GRAMMAR
        assert "binary_functions" in GRAMMAR
        assert "unary_no_window" in GRAMMAR
        assert "operators" in GRAMMAR
        assert "constants" in GRAMMAR
        assert "windows" in GRAMMAR

    def test_features(self):
        """Test features list"""
        features = GRAMMAR["features"]
        assert "close" in features
        assert "volume" in features
        assert "open" in features
        assert "high" in features
        assert "low" in features
        assert "amount" in features

    def test_unary_functions(self):
        """Test unary functions with window"""
        funcs = [f[0] for f in GRAMMAR["unary_functions"]]
        assert "ts_mean" in funcs
        assert "ts_std" in funcs
        assert "ts_rank" in funcs

    def test_binary_functions(self):
        """Test binary functions"""
        funcs = [f[0] for f in GRAMMAR["binary_functions"]]
        assert "ts_corr" in funcs
        assert "ts_cov" in funcs

    def test_operators(self):
        """Test operators"""
        ops = GRAMMAR["operators"]
        assert "+" in ops
        assert "-" in ops
        assert "*" in ops
        assert "/" in ops

    def test_windows(self):
        """Test window sizes"""
        windows = GRAMMAR["windows"]
        assert 5 in windows
        assert 10 in windows
        assert 20 in windows
        assert 30 in windows
        assert 60 in windows
        assert 120 in windows


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
