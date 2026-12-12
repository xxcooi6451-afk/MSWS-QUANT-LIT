"""Bridge gp_v2 factor templates into GP v2.0 Lisp expressions.

The template registry stores expressions in a third notation, e.g.

    close_t / close_{t-n} - 1
    (close_t - ts_mean(close, n)) / ts_std(close, n)
    if(volume > ts_mean(volume, n), close_t / close_{t-n} - 1, 0)

Neither the GP search (Lisp) nor the legacy DSL can evaluate these directly,
and ``FactorTemplate.instantiate`` does not substitute parameters (it looks for
a ``{n}`` placeholder the templates never contain). This module therefore
parses the template notation itself and emits GP v2.0 Lisp, substituting
parameters positionally.

Output is consumable by ``lisp_eval.evaluate_lisp_expression`` and by
``ExpressionTree.from_lisp``.
"""

import re
from typing import Any

# Template function name -> Lisp rolling/cross-sectional operator stem
_ROLLING_FNS = {
    "ts_mean": "ts_mean",
    "ts_std": "ts_std",
    "ts_min": "ts_min",
    "ts_max": "ts_max",
    "ts_sum": "ts_sum",
    "ts_rank": "ts_rank",
    "ts_returns": "ts_return",
    "ts_return": "ts_return",
    "ts_corr": "ts_corr",
    "ts_beta": "ts_beta",
}
_CS_FNS = {
    "cs_rank": "cs_rank",
    "cs_zscore": "cs_zscore",
    "cs_mean": "cs_mean",
    "cs_std": "cs_std",
}
_BINARY_FNS = {"max": "max", "min": "min"}

_TOKEN_RE = re.compile(r"""
    \{[A-Za-z_]\w*-[A-Za-z0-9_]+\}   # {t-n} lag ref
  | [A-Za-z_]\w*(?:\{t-[A-Za-z0-9_]+\})?  # ident or ident_{t-n}
  | \d+(?:\.\d+)?                   # number
  | >=|<=|>|<                       # comparison
  | [()+\-*/,]                      # punctuation
""", re.VERBOSE)

_COMPARISONS = (">", "<", ">=", "<=")


class _Parser:
    def __init__(self, tokens: list[str], params: dict[str, Any]):
        self.tokens = tokens
        self.pos = 0
        self.params = params
        self.window: int | None = None

    # ---------------------------------------------------------------- helpers
    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> str | None:
        tok = self._peek()
        if tok is not None:
            self.pos += 1
        return tok

    def _expect(self, tok: str) -> None:
        got = self._next()
        if got != tok:
            raise ValueError(f"expected {tok!r}, got {got!r}")

    def _resolve(self, tok: str) -> str:
        """Resolve a bare identifier that may be a parameter name."""
        if tok in self.params:
            return str(self.params[tok])
        return tok

    def _window_value(self, tok: str) -> int:
        v = self._resolve(tok)
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return 20

    # ---------------------------------------------------------------- grammar
    def parse(self) -> str:
        out = self._comparison()
        if self.pos != len(self.tokens):
            raise ValueError(f"unexpected trailing tokens: {self.tokens[self.pos:]}")
        return out

    def _comparison(self) -> str:
        """Comparisons are encoded as differences so `if (>0)` works."""
        left = self._expr()
        while self._peek() in _COMPARISONS:
            op = self._next()
            right = self._expr()
            if op in (">", ">="):
                left = f"(sub {left} {right})"
            else:
                left = f"(sub {right} {left})"
        return left

    def _expr(self) -> str:
        node = self._term()
        while self._peek() in ("+", "-"):
            op = self._next()
            rhs = self._term()
            node = "({} {} {})".format("add" if op == "+" else "sub", node, rhs)
        return node

    def _term(self) -> str:
        node = self._factor()
        while self._peek() in ("*", "/"):
            op = self._next()
            rhs = self._factor()
            node = "({} {} {})".format("mul" if op == "*" else "div", node, rhs)
        return node

    def _factor(self) -> str:
        tok = self._peek()
        if tok == "-":
            self._next()
            return f"(neg {self._factor()})"
        if tok == "+":
            self._next()
            return self._factor()
        return self._primary()

    def _primary(self) -> str:
        tok = self._next()
        if tok is None:
            raise ValueError("unexpected end of expression")

        if tok == "(":
            node = self._expr()
            self._expect(")")
            return node

        # Function call?
        if self._peek() == "(":
            return self._call(tok)

        # Lag reference encoded directly as a token: close_{t-n}
        m = re.fullmatch(r"([A-Za-z_]\w*)\{t-([A-Za-z0-9_]+)\}", tok)
        if m:
            feature = m.group(1).rstrip("_") or "close"
            win = self._window_value(m.group(2))
            return f"(ts_delay_{win} {feature})"

        # Standalone lag token: {t-n}
        m = re.fullmatch(r"\{t-([A-Za-z0-9_]+)\}", tok)
        if m:
            win = self._window_value(m.group(1))
            return f"(ts_delay_{win} close)"

        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            return tok

        # Bare identifier, possibly with a _t suffix meaning "today"
        if tok.endswith("_t") and tok != "ts_return":
            base = tok[:-2]
            if base:
                return base
        return self._resolve(tok)

    def _call(self, name: str) -> str:
        self._expect("(")
        args: list[str] = []
        while self._peek() is not None and self._peek() != ")":
            args.append(self._comparison())
            if self._peek() == ",":
                self._next()
            elif self._peek() != ")":
                raise ValueError(f"expected ',' or ')' in call to {name}")
        self._expect(")")

        # if(cond, a, b) with comparison encoded as a difference
        if name == "if" and len(args) == 3:
            return f"(if {args[0]} {args[1]} {args[2]})"

        if name in _ROLLING_FNS and len(args) >= 1:
            stem = _ROLLING_FNS[name]
            if len(args) >= 2 and re.fullmatch(r"\d+(?:\.\d+)?", args[-1]):
                window = int(float(args[-1]))
                operands = args[:-1]
            else:
                window = 20
                operands = args
            return f"({stem}_{window} {' '.join(operands)})"

        if name in _CS_FNS and args:
            return f"({_CS_FNS[name]} {args[0]})"

        if name in _BINARY_FNS and len(args) >= 2:
            return f"({_BINARY_FNS[name]} {args[0]} {args[1]})"

        # Unknown function: keep first argument to stay evaluable
        return args[0] if args else "0"


def translate_template_expression(expr: str,
                                  params: dict[str, Any] | None = None
                                  ) -> str:
    """Translate template notation into a GP v2.0 Lisp expression."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("empty template expression")
    text = expr.strip()
    tokens = _TOKEN_RE.findall(text)
    if not tokens:
        raise ValueError(f"no tokens parsed from: {expr!r}")
    return _Parser(tokens, dict(params or {})).parse()


def _extract_window_from_token(tok: str) -> int | None:
    """Extract window value from lag token like close_{t-n}."""
    m = re.fullmatch(r"([A-Za-z_]\w*)\{t-([A-Za-z0-9_]+)\}", tok)
    if m:
        return 20  # default, actual resolution happens in _Parser
    return None


def templates_to_lisp(template_names: list[str] | None = None,
                      param_overrides: dict[str, dict[str, Any]] | None = None
                      ) -> dict[str, str]:
    """Translate a set of registry templates into Lisp expressions.

    Args:
        template_names: names to use; defaults to every registered template.
        param_overrides: optional {template_name: {param: value}} overrides;
            unspecified parameters fall back to the template defaults.

    Returns:
        {template_name: lisp_expression}, skipping templates that fail to
        translate (best-effort).
    """
    from quant.factors.mining.gp_v2.templates import get_default_registry

    registry = get_default_registry()
    try:
        all_templates = {t.name: t for t in registry.list_all()}
    except Exception:
        all_templates = dict(getattr(registry, "_templates", {}))

    names = template_names or list(all_templates.keys())
    out: dict[str, str] = {}
    for name in names:
        tpl = all_templates.get(name)
        if tpl is None:
            continue
        params = tpl.get_default_params()
        params.update((param_overrides or {}).get(name, {}))
        try:
            out[name] = translate_template_expression(tpl.expression, params)
        except Exception:
            continue
    return out


__all__ = [
    "translate_template_expression",
    "templates_to_lisp",
]
