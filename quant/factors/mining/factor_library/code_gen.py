"""Factor Code & Formula Generator

Turns a GP v2.0 Lisp expression into:
  - readable, runnable pandas/numpy code
  - a LaTeX formula for display

Example
-------
>>> gen = FactorCodeGenerator()
>>> out = gen.generate("(neg (ts_mean_10 close))")
>>> print(out["code"])
>>> print(out["latex"])
"""

from typing import Any

from .lisp_eval import _TOKEN_RE, parse  # noqa: F401  (reuse parser surface)


def _standard_feature_lines() -> list[str]:
    return [
        f"    {key} = np.asarray(data.get('{key}', close), dtype=float)"
        for key in ("open", "high", "low", "volume", "vwap", "turnover")
    ]


class FactorCodeGenerator:
    """Generate Python code and LaTeX for Lisp factor expressions."""

    ROLLING_OPS = {
        'ts_mean': 'mean', 'ts_std': 'std', 'ts_max': 'max',
        'ts_min': 'min', 'ts_sum': 'sum', 'ts_rank': 'rank',
    }
    SHIFT_OPS = {'ts_delay': 'shift'}
    DIFF_OPS = {'ts_delta': 'diff'}
    RETURN_OPS = {'ts_return': 'pct_change'}
    UNARY = {
        'neg': '-', 'abs': 'np.abs', 'log': 'np.log',
        'sqrt': 'np.sqrt', 'exp': 'np.exp', 'sin': 'np.sin',
        'cos': 'np.cos', 'tan': 'np.tan',
    }
    BINARY_SYM = {
        'add': '+', 'sub': '-', 'mul': '*', 'div': '/',
        'pow': '**', 'max': 'np.maximum', 'min': 'np.minimum',
    }
    LATEX_UNARY = {
        'neg': lambda a: rf'\left(-{a}\right)',
        'abs': lambda a: rf'\left|{a}\right|',
        'log': lambda a: rf'\log\left({a}\right)',
        'sqrt': lambda a: rf'\sqrt{{\left|{a}\right|}}',
        'exp': lambda a: rf'e^{{{a}}}',
        'sin': lambda a: rf'\sin\left({a}\right)',
        'cos': lambda a: rf'\cos\left({a}\right)',
        'tan': lambda a: rf'\tan\left({a}\right)',
    }
    LATEX_BINARY = {
        'add': lambda a, b: rf'{a} + {b}',
        'sub': lambda a, b: rf'{a} - {b}',
        'mul': lambda a, b: rf'{a} \times {b}',
        'div': lambda a, b: rf'\frac{{{a}}}{{{b}}}',
        'pow': lambda a, b: rf'{a}^{{{b}}}',
        'max': lambda a, b: rf'\max\left({a}, {b}\right)',
        'min': lambda a, b: rf'\min\left({a}, {b}\right)',
    }

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _is_number(tok: str) -> bool:
        try:
            float(tok)
        except (TypeError, ValueError):
            return False
        else:
            return True

    @staticmethod
    def _split_rolling(op: str):
        parts = op.split('_')
        if parts and parts[-1].isdigit():
            return '_'.join(parts[:-1]), int(parts[-1])
        return op, None

    # ------------------------------------------------------------- code side
    def _expr_code(self, node: Any, data_keys: dict[str, str]) -> str:
        """Recursively produce a single pandas/numpy expression string."""
        if isinstance(node, str):
            if self._is_number(node):
                return node
            return data_keys.get(node, node)
        if not node:
            return "0.0"

        op = node[0]
        args = node[1:]

        # unary
        if op in self.UNARY and len(args) >= 1:
            a = self._expr_code(args[0], data_keys)
            if op == 'neg':
                return f"(-{a})"
            return f"{self.UNARY[op]}({a})"

        # binary
        if op in self.BINARY_SYM and len(args) >= 2:
            a = self._expr_code(args[0], data_keys)
            b = self._expr_code(args[1], data_keys)
            if op in ('max', 'min'):
                return f"{self.BINARY_SYM[op]}({a}, {b})"
            if op == 'div':
                return f"({a} / ({b} + 1e-8))"
            return f"({a} {self.BINARY_SYM[op]} {b})"

        # cross-sectional
        if op.startswith('cs_') and args:
            a = self._expr_code(args[0], data_keys)
            mapping = {
                'cs_rank': f'rank_cs({a})',
                'cs_zscore': f'zscore_cs({a})',
                'cs_mean': f'mean_cs({a})',
                'cs_std': f'std_cs({a})',
                'cs_max': f'max_cs({a})',
                'cs_min': f'min_cs({a})',
            }
            return mapping.get(op, a)

        # rolling
        if op.startswith('ts_'):
            base, window = self._split_rolling(op)
            a = self._expr_code(args[0], data_keys) if args else "0.0"
            w = window if window is not None else 10
            if base in self.ROLLING_OPS:
                return f"roll_{self.ROLLING_OPS[base]}({a}, {w})"
            if base in self.SHIFT_OPS:
                return f"shift({a}, {w})"
            if base in self.DIFF_OPS:
                return f"diff({a}, {w})"
            if base in self.RETURN_OPS:
                return f"pct_change({a}, {w})"
            if base == 'ts_zscore':
                return f"roll_zscore({a}, {w})"
            return a

        # unknown: pass first argument through
        return self._expr_code(args[0], data_keys) if args else "0.0"

    def generate_python_code(
        self,
        expr: str,
        func_name: str = "factor",
        with_header: bool = True,
    ) -> str:
        """Generate a self-contained Python function for the factor."""
        tree = parse(expr)
        data_keys = {
            "close": "close", "open": "open", "high": "high", "low": "low",
            "volume": "volume", "vwap": "vwap", "turnover": "turnover",
        }
        body_expr = self._expr_code(tree, data_keys)

        lines: list[str] = []
        if with_header:
            lines.append("# -*- coding: utf-8 -*-")
            lines.append('"""')
            lines.append("Auto-generated factor code (GP v2.0)")
            lines.append("Expression: " + expr)
            lines.append('"""')
            lines.append("import numpy as np")
            lines.append("import pandas as pd")
            lines.append("")
            lines.append("")
        lines.append(f"def {func_name}(data: dict):")
        lines.append('    """Compute factor values.')
        lines.append("")
        lines.append("    Parameters")
        lines.append("    ----------")
        lines.append("    data : dict")
        lines.append("        Mapping of feature name -> 1-D array-like")
        lines.append("        (close, open, high, low, volume, vwap, turnover).")
        lines.append("")
        lines.append("    Returns")
        lines.append("    -------")
        lines.append("    np.ndarray")
        lines.append('    """')
        lines.append("    close = np.asarray(data.get('close'), dtype=float)"
                     if 'close' in self._used_features(tree) else
                     "    close = np.asarray(data.get('close'), dtype=float)")
        # Always bind all standard features for robustness
        lines.extend(_standard_feature_lines())
        lines.append("")
        lines.append("    # --- helper primitives ---")
        lines.append("    def roll_mean(x, w):")
        lines.append("        return pd.Series(x).rolling(w).mean().values")
        lines.append("    def roll_std(x, w):")
        lines.append("        return pd.Series(x).rolling(w).std().values")
        lines.append("    def roll_max(x, w):")
        lines.append("        return pd.Series(x).rolling(w).max().values")
        lines.append("    def roll_min(x, w):")
        lines.append("        return pd.Series(x).rolling(w).min().values")
        lines.append("    def roll_sum(x, w):")
        lines.append("        return pd.Series(x).rolling(w).sum().values")
        lines.append("    def roll_rank(x, w):")
        lines.append("        return pd.Series(x).rolling(w).rank().values")
        lines.append("    def roll_zscore(x, w):")
        lines.append("        s = pd.Series(x)")
        lines.append("        return ((s - s.rolling(w).mean()) /")
        lines.append("                (s.rolling(w).std() + 1e-8)).values")
        lines.append("    def shift(x, w):")
        lines.append("        return pd.Series(x).shift(w).values")
        lines.append("    def diff(x, w):")
        lines.append("        return pd.Series(x).diff(w).values")
        lines.append("    def pct_change(x, w):")
        lines.append("        return pd.Series(x).pct_change(w).values")
        lines.append("    def rank_cs(x):")
        lines.append("        return pd.Series(x).rank().values")
        lines.append("    def zscore_cs(x):")
        lines.append("        return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)")
        lines.append("    def mean_cs(x):")
        lines.append("        return np.full_like(x, np.nanmean(x))")
        lines.append("    def std_cs(x):")
        lines.append("        return np.full_like(x, np.nanstd(x))")
        lines.append("    def max_cs(x):")
        lines.append("        return np.full_like(x, np.nanmax(x))")
        lines.append("    def min_cs(x):")
        lines.append("        return np.full_like(x, np.nanmin(x))")
        lines.append("")
        lines.append("    return " + body_expr)
        return "\n".join(lines)

    @staticmethod
    def _used_features(node: Any, acc: set | None = None) -> set:
        if acc is None:
            acc = set()
        if isinstance(node, str):
            if node in ("close", "open", "high", "low", "volume", "vwap",
                        "turnover"):
                acc.add(node)
            return acc
        for child in node:
            FactorCodeGenerator._used_features(child, acc)
        return acc

    # ------------------------------------------------------------ latex side
    def _expr_latex(self, node: Any) -> str:
        if isinstance(node, str):
            names = {
                "close": r"C", "open": r"O", "high": r"H", "low": r"L",
                "volume": r"V", "vwap": r"\text{VWAP}",
                "turnover": r"\text{TO}",
            }
            return names.get(node, node)
        if not node:
            return "0"
        op = node[0]
        args = node[1:]

        if op in self.LATEX_UNARY and args:
            return self.LATEX_UNARY[op](self._expr_latex(args[0]))
        if op in self.LATEX_BINARY and len(args) >= 2:
            return self.LATEX_BINARY[op](
                self._expr_latex(args[0]), self._expr_latex(args[1]))
        if op.startswith('cs_') and args:
            inner = self._expr_latex(args[0])
            mapping = {
                'cs_rank': rf'\mathrm{{rank}}\left({inner}\right)',
                'cs_zscore': rf'Z\left({inner}\right)',
                'cs_mean': rf'\overline{{{inner}}}',
                'cs_std': rf'\sigma\left({inner}\right)',
                'cs_max': rf'\max\left({inner}\right)',
                'cs_min': rf'\min\left({inner}\right)',
            }
            return mapping.get(op, inner)
        if op.startswith('ts_'):
            base, window = self._split_rolling(op)
            w = window if window is not None else 10
            inner = self._expr_latex(args[0]) if args else "0"
            mapping = {
                'ts_mean': r'\mathrm{MA}_{%d}\left(%s\right)',
                'ts_std': r'\mathrm{STD}_{%d}\left(%s\right)',
                'ts_max': r'\mathrm{MAX}_{%d}\left(%s\right)',
                'ts_min': r'\mathrm{MIN}_{%d}\left(%s\right)',
                'ts_sum': r'\mathrm{SUM}_{%d}\left(%s\right)',
                'ts_rank': r'\mathrm{TSRANK}_{%d}\left(%s\right)',
                'ts_delay': r'\mathrm{DELAY}_{%d}\left(%s\right)',
                'ts_delta': r'\Delta_{%d}\left(%s\right)',
                'ts_return': r'\mathrm{RET}_{%d}\left(%s\right)',
                'ts_zscore': r'Z_{%d}\left(%s\right)',
            }
            if base in mapping:
                return mapping[base] % (w, inner)
            return inner
        return self._expr_latex(args[0]) if args else "0"

    def generate_latex(self, expr: str, inline: bool = False) -> str:
        """Generate a LaTeX formula for the factor."""
        tree = parse(expr)
        body = self._expr_latex(tree)
        if inline:
            return "$" + body + "$"
        return "\\begin{equation}\nf = " + body + "\n\\end{equation}"

    # ---------------------------------------------------------------- public
    def generate(self, expr: str, func_name: str = "factor") -> dict[str, str]:
        """Return both generated code and LaTeX for one expression."""
        try:
            code = self.generate_python_code(expr, func_name=func_name)
        except Exception as e:  # pragma: no cover - defensive
            code = f"# code generation failed: {e}"
        try:
            latex = self.generate_latex(expr, inline=True)
        except Exception as e:  # pragma: no cover - defensive
            latex = "{: g}eneration failed: {}".format(*e)
        return {"expression": expr, "code": code, "latex": latex}


def generate_factor_code(expr: str, func_name: str = "factor") -> dict[str, str]:
    """Convenience wrapper."""
    return FactorCodeGenerator().generate(expr, func_name=func_name)


__all__ = [
    "FactorCodeGenerator",
    "generate_factor_code",
]
