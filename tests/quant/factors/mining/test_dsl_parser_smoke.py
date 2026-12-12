"""DSL parser smoke tests.

Converted from ``quant/factors/mining/dsl/test_parser.py``, which was a
script-style file living inside the source package: it printed results at
import time and was never collected by pytest, so its coverage was lost.

Kept as a parametrised suite so every expression is reported individually.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quant.factors.mining.dsl.parser import (
    compile_expression,
    evaluate_expression,
    parse_expression,
)

EXPRESSIONS = [
    "ts_rank(close, 20)",
    "ts_zscore(volume, 10)",
    "ts_rank(close, 20) + ts_zscore(volume, 10)",
    "ts_corr(close, volume, 20)",
    "cs_rank(close)",
    "cs_zscore(volume)",
    "if(close > 100, 1, -1)",
    "zscore(close)",
    "ts_delta(close, 5)",
    "ts_returns(close, 1)",
    "ts_log(close)",
    "ts_sqrt(volume)",
    "ts_abs(close - 100)",
    "ts_sign(close - 100)",
    "ts_reverse(close)",
    "ts_decay(close, 10)",
    "ts_sum(close, volume, 5)",
    "ts_prod(close, volume, 5)",
    "ts_beta(close, volume, 20)",
    "ts_regression(close, volume, 20)",
    "cs_mean(close)",
    "cs_std(close)",
    "cs_sum(close)",
    "cs_prod(close)",
    "rank(close)",
]


@pytest.fixture
def dsl_data():
    rng = np.random.RandomState(11)
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    assets = ["A", "B", "C"]
    return {
        "close": pd.DataFrame(
            rng.randn(100, 3).cumsum(axis=0) + 100,
            index=dates, columns=assets),
        "volume": pd.DataFrame(
            rng.rand(100, 3) * 1e6, index=dates, columns=assets),
    }


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_expression_parses_and_evaluates(expr, dsl_data):
    # Parsing must succeed
    parse_expression(expr)
    # Evaluation must return something with a shape or a scalar
    result = evaluate_expression(expr, dsl_data)
    assert result is not None
    if hasattr(result, "shape"):
        assert result.shape[0] == 100


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_expression_compiles(expr, dsl_data):
    compiled = compile_expression(expr)
    out = compiled(dsl_data)
    assert out is not None


def test_compile_expression_arithmetic(dsl_data):
    compiled = compile_expression(
        "ts_rank(close, 20) + ts_zscore(volume, 10)")
    result = compiled(dsl_data)
    assert result.shape == (100, 3)


def test_assignment_expression(dsl_data):
    result = evaluate_expression(
        "my_factor = ts_rank(close, 20)\n"
        "my_factor + ts_zscore(volume, 10)",
        dsl_data,
    )
    assert result.shape == (100, 3)
