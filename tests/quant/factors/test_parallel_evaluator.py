"""Tests for batch evaluation parallelism.

The process path needs OS IPC (named pipes on Windows) which some sandboxes
deny, so those tests skip when a pool cannot be created.
"""
import numpy as np
import pandas as pd
import pytest

from quant.services.advanced_mining import UnifiedEvaluator, VectorizedConfig
from quant.services.advanced_mining.unified_evaluator import FactorMetrics


def _pool_available() -> bool:
    try:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=1) as pool:
            pool.submit(int, 1).result(timeout=30)
    except Exception:
        return False
    else:
        return True


POOL_AVAILABLE = _pool_available()


def test_factor_metrics_serializes_correction_fields():
    metrics = FactorMetrics(
        factor_expr="close",
        correction_rejected=True,
        correction_threshold=0.025,
        correction_p_value=0.01,
    )
    payload = metrics.to_dict()
    assert payload["correction_rejected"] is True
    assert payload["correction_threshold"] == 0.025
    assert payload["correction_p_value"] == 0.01


def test_unified_module_exports_vectorized_config():
    from quant.services.advanced_mining import unified_evaluator

    assert unified_evaluator.VectorizedConfig is VectorizedConfig
    assert "VectorizedConfig" in unified_evaluator.__all__


def test_process_pool_rejects_non_positive_worker_count(panel):
    p, fwd = panel
    ev = UnifiedEvaluator(p, fwd, VectorizedConfig(n_jobs=1, min_periods=5))
    try:
        with pytest.raises(ValueError, match="n_jobs must be positive"):
            ev._get_process_pool(0)
    finally:
        ev.close_process_pool()


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(5)
    T, N = 200, 30
    dates = pd.date_range("2021-01-01", periods=T, freq="D")
    cols = [f"S{i:02d}" for i in range(N)]
    rets = rng.normal(0, 0.01, (T, N))
    close = pd.DataFrame(100 + np.cumsum(rets, axis=0), index=dates, columns=cols)
    p = {
        "close": close,
        "open": close * (1 + rng.normal(0, 0.002, close.shape)),
        "high": close * (1 + np.abs(rng.normal(0, 0.003, close.shape))),
        "low": close * (1 - np.abs(rng.normal(0, 0.003, close.shape))),
        "volume": pd.DataFrame(np.abs(rng.normal(1e6, 2e5, close.shape)), index=dates, columns=cols),
        "amount": pd.DataFrame(np.abs(rng.normal(1e8, 2e7, close.shape)), index=dates, columns=cols),
    }
    fwd = pd.DataFrame(rets, index=dates, columns=cols).shift(-1)
    return p, fwd


EXPRS = [
    "ts_mean(close, 5)",
    "ts_std(close, 10)",
    "ts_rank(close, 10)",
    "ts_corr(close, volume, 10)",
    "ts_delta(close, 5)",
    "ts_min(close, 5)",
    "ts_max(close, 5)",
    "ts_sum(volume, 5)",
    "ts_mean(close, 20)",
    "ts_rank(ts_delta(close, 5), 20)",
]


def test_serial_batch_matches_single(panel):
    p, fwd = panel
    ev = UnifiedEvaluator(p, fwd, VectorizedConfig(n_jobs=1, use_cache=True, min_periods=5))
    batch = ev.evaluate_batch(EXPRS, n_jobs=1)
    for expr in EXPRS:
        single = ev.compute_metrics(expr)
        assert abs(batch[expr].icir - single.icir) < 1e-9


@pytest.mark.skipif(not POOL_AVAILABLE, reason="process pool unavailable (sandbox IPC)")
def test_process_batch_matches_serial(panel):
    p, fwd = panel
    serial = UnifiedEvaluator(p, fwd, VectorizedConfig(n_jobs=1, use_cache=True, min_periods=5))
    ref = serial.evaluate_batch(EXPRS, n_jobs=1)

    pooled = UnifiedEvaluator(p, fwd, VectorizedConfig(n_jobs=2, use_cache=True, min_periods=5))
    try:
        got = pooled.evaluate_batch(EXPRS, n_jobs=2)
    finally:
        pooled.close_process_pool()

    for expr in EXPRS:
        assert abs(got[expr].icir - ref[expr].icir) < 1e-9


def test_small_batch_does_not_use_processes(panel):
    """Below the threshold the in-process path must be used (no pool object)."""
    p, fwd = panel
    ev = UnifiedEvaluator(p, fwd, VectorizedConfig(n_jobs=4, use_cache=True, min_periods=5))
    ev.evaluate_batch(EXPRS[:3], n_jobs=4)
    assert getattr(ev, "_process_pool", None) is None


def test_fallback_warns_when_pool_unavailable(panel):
    if POOL_AVAILABLE:
        pytest.skip("pool is available; fallback path not exercised")
    p, fwd = panel
    ev = UnifiedEvaluator(p, fwd, VectorizedConfig(n_jobs=4, use_cache=True, min_periods=5))
    with pytest.warns(RuntimeWarning, match="process-pool parallelism unavailable"):
        results = ev.evaluate_batch(EXPRS, n_jobs=4)
    assert len(results) == len(EXPRS)
