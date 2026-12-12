"""Parity tests for the compiled evaluator and fast rolling kernels."""
import numpy as np
import pandas as pd
import pytest

from quant.factors.compiler import CompiledEvaluator, fast_ops
from quant.factors_zoo import base as B
from quant.services.advanced_mining import parse_expression
from quant.services.advanced_mining.expression_evaluator import ExpressionEvaluator


@pytest.fixture()
def panel():
    rng = np.random.default_rng(21)
    T, N = 120, 12
    dates = pd.date_range("2021-01-01", periods=T, freq="D")
    cols = ["S%02d" % i for i in range(N)]
    rets = rng.normal(0, 0.01, (T, N))
    close = pd.DataFrame(100 + np.cumsum(rets, axis=0), index=dates, columns=cols)
    vol = pd.DataFrame(np.abs(rng.normal(1e6, 2e5, (T, N))), index=dates, columns=cols)
    vol.iloc[3:6, 0:2] = np.nan
    return {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.003, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.003, close.shape))),
        "volume": vol,
        "amount": pd.DataFrame(np.abs(rng.normal(1e8, 2e7, close.shape)), index=dates, columns=cols),
    }


EXPRESSIONS = [
    "close",
    "ts_mean(close, 5)",
    "ts_std(close, 10)",
    "ts_rank(close, 10)",
    "ts_min(close, 5)",
    "ts_max(close, 5)",
    "ts_argmax(close, 5)",
    "ts_sum(volume, 5)",
    "ts_delta(close, 5)",
    "ts_returns(close, 5)",
    "ts_corr(close, volume, 5)",
    "ts_corr(close, volume, 10)",
    "ts_cov(close, volume, 5)",
    "ts_cov(close, volume, 10)",
    "ts_rank(ts_corr(close, volume, 10), 20)",
    "ts_rank(ts_delta(close, 5) / ts_std(ts_delta(close, 5), 20), 20)",
    "((close * high) + ts_std(low, 30)) / (ts_mean(volume, 20) + 1)",
    "(ts_delta(close, 5) + ts_delta(close, 5)) / ts_mean(close, 10)",
    "ts_zscore(close, 10)",
    "ts_abs(ts_delta(close, 1))",
]


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_compiled_matches_baseline(panel, expr):
    node = parse_expression(expr)
    base = ExpressionEvaluator(panel).evaluate(node)
    comp = CompiledEvaluator(panel).evaluate(node)
    a = base.to_numpy(dtype=float)
    b = comp.to_numpy(dtype=float)
    assert a.shape == b.shape
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.abs(np.nan_to_num(a) - np.nan_to_num(b))
    # identical NaN pattern and numeric agreement
    assert np.array_equal(np.isnan(a), np.isnan(b)) or both_nan.all()
    assert np.nanmax(diff, initial=0.0) < 1e-6


def test_cse_returns_identical_result(panel):
    expr = "(ts_corr(close, volume, 10) + ts_corr(close, volume, 10)) / 2"
    node = parse_expression(expr)
    base = ExpressionEvaluator(panel).evaluate(node)
    comp = CompiledEvaluator(panel).evaluate(node)
    assert np.allclose(base.to_numpy(float), comp.to_numpy(float), equal_nan=True)


def test_constant_cache_reused(panel):
    ev = CompiledEvaluator(panel)
    node = parse_expression("close + 1")
    ev.evaluate(node)
    assert 1.0 in ev._const_cache
    assert ev._const_cache[1.0] is ev._constant_panel(1.0)


def test_set_panel_invalidates_constant_cache(panel):
    ev = CompiledEvaluator(panel)
    ev.evaluate(parse_expression("close + 1"))
    assert ev._const_cache
    ev.set_panel(panel)
    assert not ev._const_cache


class TestFastOps:
    @pytest.mark.parametrize("n", [5, 10, 20])
    def test_rolling_corr_matches_pandas(self, panel, n):
        ref = B.ts_corr(panel["close"], panel["volume"], n)
        got = fast_ops.rolling_corr(panel["close"], panel["volume"], n)
        assert np.allclose(ref.to_numpy(float), got.to_numpy(float),
                           rtol=1e-6, atol=1e-6, equal_nan=True)

    @pytest.mark.parametrize("n", [5, 10, 20])
    def test_rolling_cov_matches_pandas(self, panel, n):
        ref = B.ts_cov(panel["close"], panel["volume"], n)
        got = fast_ops.rolling_cov(panel["close"], panel["volume"], n)
        assert np.allclose(ref.to_numpy(float), got.to_numpy(float),
                           rtol=1e-6, atol=1e-4, equal_nan=True)

    def test_large_window_falls_back_to_pandas(self, panel):
        n = fast_ops._MAX_SWV_WINDOW + 10
        ref = B.ts_corr(panel["close"], panel["volume"], n)
        got = fast_ops.rolling_corr(panel["close"], panel["volume"], n)
        assert np.allclose(ref.to_numpy(float), got.to_numpy(float), equal_nan=True)

    def test_nan_windows_are_nan(self, panel):
        got = fast_ops.rolling_corr(panel["close"], panel["volume"], 5)
        assert np.isnan(got.to_numpy(float)).any()
