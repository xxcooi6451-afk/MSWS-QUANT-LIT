"""Threat model F1: the ``eval``-backed DSL compiler must not be escapable.

``eval(expr, {"__builtins__": {}}, local_dict)`` is not a sandbox — any object in
``local_dict`` exposes ``__class__``. ``validate_safe_expression`` blocks the
dunder/attribute/builtin routes while keeping arithmetic and pandas method
chains working.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant.factors.dsl import (
    compile_expression,
    compile_factor,
    validate_safe_expression,
)

PARSER_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "quant" / "factors" / "dsl" / "enhanced_parser.py"
).read_text(encoding="utf-8")


ESCAPES = [
    "().__class__",
    "().__class__.__bases__[0].__subclasses__()",
    "[].__class__.__mro__",
    "__import__('os').system('echo pwned')",
    "open('/etc/passwd').read()",
    "getattr((), '__class__')",
    "globals()",
    "locals()",
    "eval('1+1')",
    "exec('x=1')",
    "(lambda: 1)()",
]


@pytest.mark.parametrize("expression", ESCAPES)
def test_escape_attempts_are_rejected(expression):
    with pytest.raises(ValueError):
        validate_safe_expression(expression)
    with pytest.raises(ValueError):
        compile_factor(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "close * 2",
        "(close - volume) / 2",
        "close.rolling(3).mean()",
        "close.where(close > 0, 0.0)",
        "2 ** 3 + 1",
    ],
)
def test_legitimate_expressions_are_accepted(expression):
    validate_safe_expression(expression)


def test_compiled_expression_still_evaluates():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    fn = compile_factor("close * 2 + 1")
    result = fn({"close": frame})
    assert list(result["a"]) == [3.0, 5.0, 7.0]


def test_rejected_expression_does_not_pollute_the_cache():
    parser_fn = compile_factor("close + 1")
    with pytest.raises(ValueError):
        compile_factor("__import__('os')")
    # the previously compiled expression is still usable
    assert list(parser_fn({"close": pd.DataFrame({"a": [1.0]})})["a"]) == [2.0]


# -- root fix: no eval anywhere in the compiler ------------------------------


def test_compiler_no_longer_uses_eval():
    """Threat model F1 root fix: the module must not call ``eval``."""
    import ast as _ast

    tree = _ast.parse(PARSER_SOURCE)
    dangerous = [
        node.func.id
        for node in _ast.walk(tree)
        if isinstance(node, _ast.Call)
        and isinstance(node.func, _ast.Name)
        and node.func.id in {"eval", "exec", "compile"}
    ]
    assert dangerous == [], f"still calling {dangerous}"
    assert "compile_expression" in PARSER_SOURCE


def test_interpreter_resolves_names_only_from_local_dict():
    fn = compile_expression("close + 1")
    with pytest.raises(NameError):
        fn({})  # no builtins fallback
    assert list(fn({"close": pd.DataFrame({"a": [1.0]})})["a"]) == [2.0]


def test_interpreter_supports_pandas_chains_and_operators():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    chain = compile_expression("close.rolling(2).mean()")
    assert chain({"close": frame})["a"].iloc[-1] == pytest.approx(3.5)

    comparison = compile_expression("close > 2")
    assert list(comparison({"close": frame})["a"]) == [False, False, True, True]

    indexed = compile_expression('close["a"] * 2')
    assert list(indexed({"close": frame})) == [2.0, 4.0, 6.0, 8.0]


def test_interpreter_rejects_unknown_nodes_and_kwargs_splat():
    with pytest.raises(ValueError):
        compile_expression("close.rolling(2, **{'min_periods': 1})")
    with pytest.raises(ValueError):
        compile_expression("f'{close}'")({})
