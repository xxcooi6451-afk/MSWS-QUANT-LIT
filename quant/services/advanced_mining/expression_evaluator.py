"""Expression Evaluator for Alpha101-style expression trees."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .expression_tree import ExprNode, NodeType


class ExpressionEvaluator:
    """Evaluates expression trees on panel data."""

    def __init__(self, panel: dict[str, pd.DataFrame]):
        self.panel: dict[str, pd.DataFrame] = panel
        self._function_map: dict[str, Callable[..., pd.DataFrame]] = self._build_function_map()

    def _build_function_map(self) -> dict[str, Callable[..., pd.DataFrame]]:
        """Map function names to implementations."""
        from quant.factors_zoo.base import (
            delta,
            ts_corr,
            ts_cov,
            ts_max,
            ts_mean,
            ts_min,
            ts_prod,
            ts_rank,
            ts_std,
        )
        from quant.factors_zoo.base import (
            ts_argmax as _ts_argmax,
        )
        from quant.factors_zoo.base import (
            ts_argmin as _ts_argmin,
        )


        def ts_zscore(x: pd.DataFrame, n: int) -> pd.DataFrame:
            m = ts_mean(x, n)
            s = ts_std(x, n)
            return (x - m) / s.replace(0, np.nan)

        def ts_delta(x: pd.DataFrame, n: int) -> pd.DataFrame:
            return delta(x, n)

        def ts_returns(x: pd.DataFrame, n: int) -> pd.DataFrame:
            return x.pct_change(n)

        def ts_log(x: pd.DataFrame, _n: int | None = None) -> pd.DataFrame:
            return np.log(x.where(x > 0))

        def ts_sqrt(x: pd.DataFrame, _n: int | None = None) -> pd.DataFrame:
            return np.sqrt(x.where(x >= 0))

        def ts_sum(x: pd.DataFrame, n: int) -> pd.DataFrame:
            return x.rolling(n, min_periods=n).sum()

        def cs_zscore(x: pd.DataFrame) -> pd.DataFrame:
            std = x.std(axis=1, ddof=1).replace(0, np.nan)
            return x.sub(x.mean(axis=1), axis=0).div(std, axis=0)

        def where(condition: pd.DataFrame, x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
            return x.where(condition > 0, y)

        # Unary functions (with window)
        unary_with_window: dict[str, Callable[..., pd.DataFrame]] = {
            "ts_rank": lambda x, n: ts_rank(x, n),
            "ts_zscore": ts_zscore,
            "ts_delta": ts_delta,
            "ts_returns": ts_returns,
            "ts_mean": lambda x, n: ts_mean(x, n),
            "ts_std": lambda x, n: ts_std(x, n),
            "ts_min": lambda x, n: ts_min(x, n),
            "ts_max": lambda x, n: ts_max(x, n),
            "ts_prod": lambda x, n: ts_prod(x, n),
            "ts_argmax": _ts_argmax,
            "ts_argmin": _ts_argmin,
            "ts_sum": ts_sum,
            "ts_delay": lambda x, n: x.shift(n),
        }

        # Unary functions (no window)
        unary_no_window: dict[str, Callable[..., pd.DataFrame]] = {
            "ts_log": ts_log,
            "ts_sqrt": ts_sqrt,
            "ts_abs": lambda x, _n=None: x.abs(),
            "ts_sign": lambda x, _n=None: np.sign(x),
            "cs_rank": lambda x: x.rank(axis=1),
            "cs_zscore": cs_zscore,
            "where": where,
        }

        # Binary functions (with window)
        binary_with_window: dict[str, Callable[..., pd.DataFrame]] = {
            "ts_corr": lambda x, y, n: ts_corr(x, y, n),
            "ts_cov": lambda x, y, n: ts_cov(x, y, n),
        }

        return {
            **unary_with_window,
            **unary_no_window,
            **binary_with_window,
        }

    def evaluate_from_string(self, expression: str, panel: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
        """Parse and evaluate expression string."""
        from .expression_tree import parse_expression
        node = parse_expression(expression)
        if panel is not None:
            self.panel = panel
        return self.evaluate(node)

    def evaluate(self, node: ExprNode) -> pd.DataFrame:
        """Evaluate expression tree on panel data."""
        if node.node_type == NodeType.FEATURE:
            if node.value not in self.panel:
                raise ValueError(f"Feature {node.value} not in panel")
            return self.panel[node.value]
        if node.node_type == NodeType.CONSTANT:
            close = self.panel["close"]
            # Workaround for pandas 3.0: create DataFrame first, then set index/columns
            df = pd.DataFrame(
                np.full((len(close.index), len(close.columns)), float(node.value)),
                dtype=float
            )
            df.index = close.index
            df.columns = close.columns
            return df
        if node.node_type == NodeType.FUNCTION:
            func = self._function_map.get(node.value)
            if func is None:
                raise ValueError(f"Unknown function: {node.value}")
            if len(node.children) == 1:
                arg = self.evaluate(node.children[0])
                if node.window is not None:
                    return func(arg, node.window)
                return func(arg)
            if len(node.children) == 2:
                left = self.evaluate(node.children[0])
                right = self.evaluate(node.children[1])
                if node.window is not None:
                    from quant.factors_zoo.base import ts_corr, ts_cov
                    if node.value == "ts_corr":
                        return ts_corr(left, right, node.window)
                    if node.value == "ts_cov":
                        return ts_cov(left, right, node.window)
                return func(left, right)
            if len(node.children) == 3 and node.value == "where":
                condition = self.evaluate(node.children[0])
                left = self.evaluate(node.children[1])
                right = self.evaluate(node.children[2])
                return func(condition, left, right)
        elif node.node_type == NodeType.OPERATOR:
            left = self.evaluate(node.children[0])
            right = self.evaluate(node.children[1])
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


__all__ = [
    "ExpressionEvaluator",
]
