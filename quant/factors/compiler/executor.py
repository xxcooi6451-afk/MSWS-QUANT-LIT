"""Compiled expression evaluation with subexpression caching.

The baseline :class:`ExpressionEvaluator` walks the tree recursively and
rebuilds every intermediate ``DataFrame`` on each call. This module adds:

* **parse + plan caching** keyed by expression string,
* **common-subexpression elimination (CSE)** within a single evaluation
  (``ExprNode`` is a frozen dataclass, so it is hashable),
* **constant caching** (a constant node currently allocates a full panel
  every time it is seen),
* dispatch of ``ts_corr`` / ``ts_cov`` to the faster :mod:`.fast_ops`
  kernels.

Semantics are unchanged; parity is asserted in
``tests/quant/factors/test_compiled_evaluator.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.services.advanced_mining.expression_evaluator import ExpressionEvaluator
from quant.services.advanced_mining.expression_tree import ExprNode, NodeType

from . import fast_ops


class CompiledEvaluator(ExpressionEvaluator):
    """Expression evaluator with CSE, caching and fast rolling kernels."""

    def __init__(self, panel: dict[str, pd.DataFrame]):
        super().__init__(panel)
        self._const_cache: dict[float, pd.DataFrame] = {}
        self._plan_cache: dict[str, ExprNode] = {}

    # -- caching helpers -------------------------------------------------
    def parse_cached(self, expression: str) -> ExprNode:
        node = self._plan_cache.get(expression)
        if node is None:
            from quant.services.advanced_mining.expression_tree import parse_expression

            node = parse_expression(expression)
            self._plan_cache[expression] = node
        return node

    def _constant_panel(self, value: float) -> pd.DataFrame:
        key = float(value)
        cached = self._const_cache.get(key)
        if cached is not None:
            return cached
        close = self.panel["close"]
        df = pd.DataFrame(
            np.full((len(close.index), len(close.columns)), key, dtype=float),
            index=close.index,
            columns=close.columns,
        )
        self._const_cache[key] = df
        return df

    def set_panel(self, panel: dict[str, pd.DataFrame]) -> None:
        """Swap the panel and invalidate shape-dependent caches."""
        self.panel = panel
        self._const_cache.clear()

    # -- evaluation ------------------------------------------------------
    def evaluate(self, node: ExprNode) -> pd.DataFrame:  # type: ignore[override]
        return self._eval(node, {})

    def evaluate_from_string(
        self, expression: str, panel: dict[str, pd.DataFrame] | None = None
    ) -> pd.DataFrame:
        if panel is not None:
            self.set_panel(panel)
        return self._eval(self.parse_cached(expression), {})

    def _eval(self, node: ExprNode, memo: dict[ExprNode, pd.DataFrame]) -> pd.DataFrame:
        cached = memo.get(node)
        if cached is not None:
            return cached

        result = self._compute(node, memo)
        memo[node] = result
        return result

    def _compute(self, node: ExprNode, memo: dict[ExprNode, pd.DataFrame]) -> pd.DataFrame:
        if node.node_type == NodeType.FEATURE:
            if node.value not in self.panel:
                raise ValueError(f"Feature {node.value} not in panel")
            return self.panel[node.value]

        if node.node_type == NodeType.CONSTANT:
            return self._constant_panel(float(node.value))

        if node.node_type == NodeType.FUNCTION:
            return self._compute_function(node, memo)

        if node.node_type == NodeType.OPERATOR:
            left = self._eval(node.children[0], memo)
            right = self._eval(node.children[1], memo)
            if node.value == "+":
                return left + right
            if node.value == "-":
                return left - right
            if node.value == "*":
                return left * right
            if node.value == "/":
                from quant.factors_zoo.base import safe_div

                return safe_div(left, right)

        raise ValueError(f"Cannot evaluate node: {node}")

    def _compute_function(self, node: ExprNode, memo: dict[ExprNode, pd.DataFrame]) -> pd.DataFrame:
        if len(node.children) == 2 and node.value in ("ts_corr", "ts_cov"):
            left = self._eval(node.children[0], memo)
            right = self._eval(node.children[1], memo)
            if node.value == "ts_corr":
                return fast_ops.rolling_corr(left, right, node.window)
            return fast_ops.rolling_cov(left, right, node.window)

        func = self._function_map.get(node.value)
        if func is None:
            raise ValueError(f"Unknown function: {node.value}")

        if len(node.children) == 1:
            arg = self._eval(node.children[0], memo)
            if node.window is not None:
                return func(arg, node.window)
            return func(arg)

        if len(node.children) == 2:
            left = self._eval(node.children[0], memo)
            right = self._eval(node.children[1], memo)
            if node.window is not None:
                from quant.factors_zoo.base import ts_corr, ts_cov

                if node.value == "ts_corr":
                    return ts_corr(left, right, node.window)
                if node.value == "ts_cov":
                    return ts_cov(left, right, node.window)
            return func(left, right)

        if len(node.children) == 3 and node.value == "where":
            condition = self._eval(node.children[0], memo)
            left = self._eval(node.children[1], memo)
            right = self._eval(node.children[2], memo)
            return func(condition, left, right)

        raise ValueError(f"Cannot evaluate node: {node}")


__all__ = ["CompiledEvaluator"]
