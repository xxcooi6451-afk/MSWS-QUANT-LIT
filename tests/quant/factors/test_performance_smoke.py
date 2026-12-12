"""Performance regression gate for the factor evaluation core.

These are deliberately generous floors: they are not benchmarks, they are
tripwires against catastrophic regressions (a 3-10x slowdown) in the hot
paths that Phase 2.1 optimised:

* vectorized metric core (ICIR/decay/turnover)
* expression evaluation end-to-end

Thresholds are absolute and conservative so they stay stable on slow CI
runners. For relative tracking see ``scripts/run_factor_benchmark.py``.
"""
import time

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.performance


FLOOR_METRIC_CORE_FPS = 8.0      # measured ~34-45 f/s on 500x200
FLOOR_EXPRESSION_FPS = 0.8       # measured ~4 f/s on 500x200


def _panel(n_dates=300, n_assets=80, seed=13):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="D")
    cols = ["S%03d" % i for i in range(n_assets)]
    rets = rng.normal(0, 0.01, (n_dates, n_assets))
    close = pd.DataFrame(100 + np.cumsum(rets, axis=0), index=dates, columns=cols)
    panel = {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.003, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.003, close.shape))),
        "volume": pd.DataFrame(np.abs(rng.normal(1e6, 2e5, close.shape)),
                               index=dates, columns=cols),
    }
    fwd = pd.DataFrame(rets, index=dates, columns=cols).shift(-1)
    return panel, fwd


def test_metric_core_throughput_floor():
    """The vectorized ICIR/decay/turnover core must stay fast."""
    from quant.factors.mining.gp_v2.evaluation import fast_metrics as fm

    rng = np.random.default_rng(1)
    fv = rng.normal(0, 1, (300, 80))
    rv = rng.normal(0, 0.01, (300, 80))

    n = 60
    t0 = time.perf_counter()
    for _ in range(n):
        fm.compute_icir(fv, rv, min_periods=20, method="spearman")
        fm.compute_stability(fv, rv, min_periods=20, method="spearman")
        fm.compute_decay(fv, rv, method="spearman")
        fm.compute_turnover(fv, min_periods=10)
    fps = n / (time.perf_counter() - t0)

    assert fps >= FLOOR_METRIC_CORE_FPS, (
        f"metric core throughput regressed: {fps:.1f} f/s < {FLOOR_METRIC_CORE_FPS:.1f} f/s floor"
    )


def test_expression_evaluation_throughput_floor():
    """End-to-end expression evaluation must stay usable."""
    from quant.services.advanced_mining import UnifiedEvaluator, VectorizedConfig

    panel, fwd = _panel()
    ev = UnifiedEvaluator(panel, fwd, VectorizedConfig(n_jobs=1, use_cache=True, min_periods=20))
    exprs = [
        "ts_mean(close, 20)",
        "ts_std(close, 10)",
        "ts_rank(close, 20)",
        "ts_corr(close, volume, 10)",
        "ts_rank(ts_corr(close, volume, 10), 20)",
        "ts_delta(close, 5) / ts_std(close, 20)",
        "ts_min(close, 10)",
        "ts_max(close, 10)",
    ]

    t0 = time.perf_counter()
    results = ev.evaluate_batch(exprs, n_jobs=1)
    fps = len(exprs) / (time.perf_counter() - t0)

    assert len(results) == len(exprs)
    assert fps >= FLOOR_EXPRESSION_FPS, (
        f"expression evaluation regressed: {fps:.2f} f/s < {FLOOR_EXPRESSION_FPS:.2f} f/s floor"
    )
