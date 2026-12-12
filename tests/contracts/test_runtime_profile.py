"""Contract: the machine-adaptive runtime profile drives concurrency.

One place resolves worker count / BLAS threads / memory budget; the parallel
helpers consult it; BLAS is pinned so a process pool does not oversubscribe.
"""
from __future__ import annotations

import os

import pytest

from quant.common import runtime_profile as rp


@pytest.fixture(autouse=True)
def _clear_profile_cache():
    rp.runtime_profile.cache_clear()
    yield
    rp.runtime_profile.cache_clear()


def test_profile_is_cached():
    assert rp.runtime_profile() is rp.runtime_profile()


def test_worker_budget_leaves_headroom_on_many_core_boxes():
    profile = rp.runtime_profile()
    assert profile.logical_cores >= 1
    assert 1 <= profile.workers <= profile.logical_cores
    if profile.logical_cores >= 4:
        assert profile.reserved_cores >= 1
        assert profile.workers < profile.logical_cores


def test_interactive_defaults_cap_cpu_and_memory(monkeypatch):
    monkeypatch.delenv("VIBE_WORKERS", raising=False)
    monkeypatch.delenv("VIBE_MEMORY_BUDGET_GB", raising=False)
    monkeypatch.setattr(rp.os, "cpu_count", lambda: 20)
    monkeypatch.setattr(rp, "_total_memory_bytes", lambda: 28 * 1024**3)
    rp.runtime_profile.cache_clear()

    profile = rp.runtime_profile()
    assert profile.workers == 6
    assert profile.memory_budget_gb == pytest.approx(16.0)


def test_explicit_batch_budget_can_exceed_interactive_cap(monkeypatch):
    monkeypatch.setenv("VIBE_WORKERS", "8")
    monkeypatch.setenv("VIBE_MEMORY_BUDGET_GB", "20")
    monkeypatch.setattr(rp.os, "cpu_count", lambda: 20)
    monkeypatch.setattr(rp, "_total_memory_bytes", lambda: 28 * 1024**3)
    rp.runtime_profile.cache_clear()

    profile = rp.runtime_profile()
    assert profile.workers == 8
    assert profile.memory_budget_gb == pytest.approx(20.0)


def test_env_override_wins(monkeypatch):
    monkeypatch.setenv("VIBE_WORKERS", "3")
    monkeypatch.setenv("VIBE_BLAS_THREADS", "2")
    rp.runtime_profile.cache_clear()
    profile = rp.runtime_profile()
    assert profile.workers == 3
    assert profile.blas_threads == 2


def test_worker_count_clamps_to_budget(monkeypatch):
    monkeypatch.setenv("VIBE_WORKERS", "4")
    rp.runtime_profile.cache_clear()
    assert rp.worker_count(None) == 4
    assert rp.worker_count(-1) == 4
    assert rp.worker_count(2) == 2
    assert rp.worker_count(999) == 4
    assert rp.worker_count(0) == 4


THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def test_apply_thread_env_pins_blas(monkeypatch):
    for name in THREAD_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    applied = rp.apply_thread_env()
    expected = str(rp.blas_threads())
    assert set(applied) == set(THREAD_ENV_NAMES)
    assert all(value == expected for value in applied.values())
    assert os.environ["OMP_NUM_THREADS"] == expected


def test_apply_thread_env_respects_existing_value(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    assert rp.apply_thread_env()["OMP_NUM_THREADS"] == "7"
    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert rp.apply_thread_env(force=True)["OMP_NUM_THREADS"] == str(
        rp.blas_threads()
    )


def test_describe_runtime_reports_the_knobs():
    text = rp.describe_runtime()
    for key in ("cores=", "workers=", "blas_threads=", "ram=", "budget="):
        assert key in text


def test_parallel_helpers_use_the_budget(monkeypatch):
    from quant.factors_zoo.evaluation import parallel

    monkeypatch.setenv("VIBE_WORKERS", "5")
    rp.runtime_profile.cache_clear()
    assert parallel.get_n_jobs(-1) == 5
    assert parallel.get_n_jobs(2) == 2
    # Legacy contract: an explicit None stays serial.
    assert parallel.get_n_jobs(None) == 1


def test_parallel_map_handles_tiny_inputs_serially():
    from quant.factors_zoo.evaluation import parallel

    assert parallel.parallel_map(abs, [-3]) == [3]
    assert parallel.parallel_map(abs, []) == []


def _double(x):
    return x * 2


def test_parallel_map_preserves_input_order(monkeypatch):
    from quant.factors_zoo.evaluation import parallel

    monkeypatch.setenv("VIBE_WORKERS", "4")
    rp.runtime_profile.cache_clear()
    out = parallel.parallel_map(_double, [5, 1, 4, 2, 3])
    assert out == [10, 2, 8, 4, 6]


def test_pool_filter_executor_respects_ceiling():
    from quant import pool

    executor = pool.filters._get_filter_executor()
    assert 8 <= executor._max_workers <= 24


# --- shared process pool -------------------------------------------------

def _triple(x: int) -> int:
    return x * 3


@pytest.fixture
def _clean_shared_pool():
    from quant.factors_zoo.evaluation import parallel

    parallel.shutdown_pool()
    yield parallel
    parallel.shutdown_pool()


def test_parallel_map_reuses_one_pool(_clean_shared_pool, monkeypatch):
    parallel = _clean_shared_pool
    monkeypatch.setenv("VIBE_WORKERS", "2")
    rp.runtime_profile.cache_clear()
    assert parallel._shared_pool is None

    assert parallel.parallel_map(_triple, [1, 2, 3, 4]) == [3, 6, 9, 12]
    first = parallel._shared_pool
    assert first is not None

    assert parallel.parallel_map(_triple, [5, 6, 7, 8]) == [15, 18, 21, 24]
    assert parallel._shared_pool is first, "second call must reuse the pool"


def test_shutdown_pool_releases_the_pool(_clean_shared_pool, monkeypatch):
    parallel = _clean_shared_pool
    monkeypatch.setenv("VIBE_WORKERS", "2")
    rp.runtime_profile.cache_clear()
    parallel.parallel_map(_triple, [1, 2, 3, 4])
    assert parallel._shared_pool is not None
    parallel.shutdown_pool()
    assert parallel._shared_pool is None


def test_reuse_can_be_disabled(_clean_shared_pool, monkeypatch):
    parallel = _clean_shared_pool
    monkeypatch.setenv("VIBE_WORKERS", "2")
    monkeypatch.setenv("VIBE_REUSE_POOL", "0")
    rp.runtime_profile.cache_clear()
    assert parallel._reuse_enabled() is False
    assert parallel.parallel_map(_triple, [1, 2, 3, 4]) == [3, 6, 9, 12]
    assert parallel._shared_pool is None, "opt-out must not keep a pool alive"


def test_mining_and_evaluation_helpers_are_picklable():
    """Nested closures cannot cross a Windows spawn boundary."""
    import pickle

    from quant.factors_zoo.evaluation import parallel

    for helper in (parallel._mine_one, parallel._eval_one):
        assert pickle.loads(pickle.dumps(helper)) is helper


def test_pytest_session_pins_blas_threads():
    """conftest must call ``apply_thread_env`` before numpy is imported.

    Without it every test session on a many-core box starts BLAS pools sized
    for the whole machine, which oversubscribes against our own process pools.
    """
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ.get(name) is not None, f"{name} was never pinned"
