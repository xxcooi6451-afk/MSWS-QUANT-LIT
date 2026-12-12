"""Lisp Expression Evaluator

GP v2.0 produces Lisp-style expressions such as:
    (neg (ts_mean_10 close))
    (add (ts_rank_close_20) (ts_rank_volume_20))

This module parses and evaluates them against a data dict of
{feature_name: np.ndarray}, reusing the same semantics as
gp_v2.initialization.heuristic_seeding.ExpressionTree.evaluate.
"""

import re
from typing import Any, TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd


_TOKEN_RE = re.compile(r'\(|\)|[^\s()]+')


def tokenize(expr: str) -> list[str]:
    """Split a Lisp expression into tokens."""
    return _TOKEN_RE.findall(expr)


def parse(expr: str) -> list[Any]:
    """Parse a Lisp expression into nested lists.

    '(neg (ts_mean_10 close))'
        -> ['neg', ['ts_mean_10', 'close']]
    """
    tokens = tokenize(expr)
    pos = [0]

    def _parse() -> list[Any] | str:
        if pos[0] >= len(tokens):
            raise ValueError("Unexpected end of expression: " + expr)
        tok = tokens[pos[0]]
        if tok == '(':
            pos[0] += 1
            node: list[Any] = []
            while pos[0] < len(tokens) and tokens[pos[0]] != ')':
                node.append(_parse())
            if pos[0] >= len(tokens):
                raise ValueError("Unbalanced parentheses: " + expr)
            pos[0] += 1  # consume ')'
            return node
        if tok == ')':
            raise ValueError("Unexpected ')': " + expr)
        pos[0] += 1
        return tok

    result = _parse()
    assert isinstance(result, list)
    return result


def _to_number(tok: str) -> float | None:
    try:
        return float(tok)
    except (TypeError, ValueError):
        return None


class LispEvaluator:
    """Evaluate parsed Lisp expression trees over panel data."""

    UNARY: set[str] = {'neg', 'abs', 'log', 'sqrt', 'exp', 'sin', 'cos', 'tan'}
    BINARY: set[str] = {'add', 'sub', 'mul', 'div', 'pow', 'max', 'min'}
    CS: set[str] = {'cs_rank', 'cs_zscore', 'cs_mean', 'cs_std', 'cs_max', 'cs_min'}

    def __init__(self, data: dict[str, np.ndarray]) -> None:
        self.data = data
        self._ref_len: int | None = None
        for v in data.values():
            if hasattr(v, '__len__'):
                self._ref_len = len(v)
                break
        if self._ref_len is None:
            raise ValueError("data dict must contain at least one array")

    def _zeros(self) -> npt.NDArray[np.float64]:
        arr = next(iter(self.data.values()))
        return np.zeros_like(np.asarray(arr, dtype=np.float64))

    def evaluate(self, node: Any) -> npt.NDArray[np.float64]:
        # Leaf token
        if isinstance(node, str):
            if node in self.data:
                return np.asarray(self.data[node], dtype=float)
            num = _to_number(node)
            if num is not None:
                return np.full(self._ref_len, num, dtype=float)
            # Unknown symbol: return zeros (defensive, avoids hard failure)
            return self._zeros()

        if not node:
            return self._zeros()

        op = node[0]
        args = node[1:]

        # Unary
        if op in self.UNARY and len(args) >= 1:
            return self._unary(op, self.evaluate(args[0]))

        # Binary
        if op in self.BINARY and len(args) >= 2:
            return self._binary(op, self.evaluate(args[0]),
                                self.evaluate(args[1]))

        # Cross-sectional
        if op in self.CS and len(args) >= 1:
            return self._cross_section(op, self.evaluate(args[0]))

        # Rolling: ts_xxx_<window>
        if op.startswith('ts_'):
            window = self._parse_window(op)
            vals = [self.evaluate(a) for a in args] if args else [self._zeros()]
            return self._rolling(op, vals, window)

        # Unknown operator: pass through first argument
        if args:
            return self.evaluate(args[0])
        return self._zeros()

    @staticmethod
    def _parse_window(op: str) -> int:
        parts = op.split('_')
        if parts and parts[-1].isdigit():
            return int(parts[-1])
        return 10

    @staticmethod
    def _base_op(op: str) -> str:
        parts = op.split('_')
        if parts and parts[-1].isdigit():
            return '_'.join(parts[:-1])
        return op

    def _unary(self, op: str, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if op == 'neg':
            return -x
        if op == 'abs':
            return np.abs(x)
        if op == 'log':
            return np.log(np.abs(x) + 1e-8)
        if op == 'sqrt':
            return np.sqrt(np.abs(x))
        if op == 'exp':
            return np.exp(np.clip(x, -10, 10))
        if op == 'sin':
            return np.sin(x)
        if op == 'cos':
            return np.cos(x)
        if op == 'tan':
            return np.tan(x)
        return x

    def _binary(self, op: str, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if op == 'add':
            return x + y
        if op == 'sub':
            return x - y
        if op == 'mul':
            return x * y
        if op == 'div':
            return x / (y + 1e-8)
        if op == 'pow':
            return np.power(np.abs(x), np.abs(y) + 1e-8)
        if op == 'max':
            return np.maximum(x, y)
        if op == 'min':
            return np.minimum(x, y)
        return x

    def _cross_section(self, op: str, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if op == 'cs_rank':
            return pd.Series(x).rank().values
        if op == 'cs_zscore':
            mu = np.nanmean(x)
            sd = np.nanstd(x)
            return (x - mu) / (sd + 1e-8)
        if op == 'cs_mean':
            return np.full_like(x, np.nanmean(x))
        if op == 'cs_std':
            return np.full_like(x, np.nanstd(x))
        if op == 'cs_max':
            return np.full_like(x, np.nanmax(x))
        if op == 'cs_min':
            return np.full_like(x, np.nanmin(x))
        return x

    def _rolling(self, op: str, vals: list[npt.NDArray[np.float64]],
                 window: int) -> npt.NDArray[np.float64]:
        base = self._base_op(op)
        x = vals[0]
        y = vals[1] if len(vals) > 1 else None
        s = pd.Series(np.asarray(x, dtype=float))
        window = max(1, int(window))
        if base == 'ts_mean':
            return s.rolling(window).mean().values
        if base == 'ts_std':
            return s.rolling(window).std().values
        if base == 'ts_max':
            return s.rolling(window).max().values
        if base == 'ts_min':
            return s.rolling(window).min().values
        if base == 'ts_sum':
            return s.rolling(window).sum().values
        if base == 'ts_rank':
            return s.rolling(window).rank().values
        if base == 'ts_delay':
            return s.shift(window).values
        if base == 'ts_delta':
            return s.diff(window).values
        if base == 'ts_zscore':
            mean = s.rolling(window).mean()
            std = s.rolling(window).std()
            return ((s - mean) / (std + 1e-8)).values
        if base == 'ts_return':
            return s.pct_change(window).values
        if base == 'ts_corr' and y is not None:
            other = pd.Series(np.asarray(y, dtype=float))
            return s.rolling(window).corr(other).values
        if base == 'ts_beta' and y is not None:
            other = pd.Series(np.asarray(y, dtype=float))
            cov = s.rolling(window).cov(other)
            var = other.rolling(window).var()
            return (cov / (var + 1e-12)).values
        return x


def evaluate_lisp_expression(expr: str,
                             data: dict[str, np.ndarray]) -> npt.NDArray[np.float64]:
    """Parse and evaluate a Lisp-style factor expression.

    Args:
        expr: e.g. '(neg (ts_mean_10 close))'
        data: {'close': array, 'volume': array, ...}

    Returns:
        numpy array of factor values aligned with data arrays.
    """
    tree = parse(expr)
    evaluator = LispEvaluator(data)
    return evaluator.evaluate(tree)


__all__ = [
    'tokenize',
    'parse',
    'LispEvaluator',
    'evaluate_lisp_expression',
]
