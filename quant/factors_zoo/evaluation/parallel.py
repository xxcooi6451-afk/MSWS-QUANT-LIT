"""Parallel Computing Utilities for Factor Evaluation.

Reference: Joblib documentation, Qlib parallel processing.
Provides parallel execution for factor evaluation, mining, and optimization.

Concurrency policy comes from :mod:`quant.common.runtime_profile`, so the
worker count follows the machine instead of a hard-coded 4. CPU-bound work
runs in a **process** pool (the GIL makes a thread pool lose here) and BLAS is
pinned to one thread per worker before the pool is created, which Windows
``spawn`` children inherit.
"""
from __future__ import annotations

import atexit
import os
import threading
from collections.abc import Callable
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from quant.common.runtime_profile import apply_thread_env, worker_count

if TYPE_CHECKING:
    import pandas as pd


def _prepare_workers() -> None:
    """Pin BLAS/OMP threads before spawning so children do not oversubscribe."""
    apply_thread_env()


# --------------------------------------------------------------------------
# Shared process pool
#
# On Windows ``spawn`` every worker re-imports the caller's module chain.  On
# this box that measured ~2-3 s per pool creation for a pandas-touching caller,
# which dwarfed the actual work for anything smaller than ~0.2 s per task.  A
# mining run calls ``parallel_map`` many times, so the pool is created once and
# reused; ``atexit`` tears it down.  Set ``VIBE_REUSE_POOL=0`` to get the old
# create-per-call behaviour.
# --------------------------------------------------------------------------
_pool_lock = threading.Lock()
_shared_pool: ProcessPoolExecutor | None = None
_shared_pool_workers: int | None = None
_atexit_registered = False


def _reuse_enabled() -> bool:
    raw = os.environ.get("VIBE_REUSE_POOL")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _dispose_shared_pool() -> None:
    """Drop the shared pool. Caller must hold ``_pool_lock``."""
    global _shared_pool, _shared_pool_workers
    pool, _shared_pool, _shared_pool_workers = _shared_pool, None, None
    if pool is not None:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:  # pragma: no cover - best-effort teardown
            pass


def _shutdown_shared_pool() -> None:
    with _pool_lock:
        _dispose_shared_pool()


def shutdown_pool() -> None:
    """Tear down the shared pool (safe to call when none exists)."""
    _shutdown_shared_pool()


def _acquire_pool(n_jobs: int) -> ProcessPoolExecutor:
    """Return a live shared pool sized for ``n_jobs``, creating if needed."""
    global _shared_pool, _shared_pool_workers, _atexit_registered
    with _pool_lock:
        if _shared_pool is not None and _shared_pool_workers != n_jobs:
            _dispose_shared_pool()
        if _shared_pool is None:
            _prepare_workers()
            _shared_pool = ProcessPoolExecutor(
                max_workers=n_jobs, initializer=_prepare_workers,
            )
            _shared_pool_workers = n_jobs
            if not _atexit_registered:
                atexit.register(_shutdown_shared_pool)
                _atexit_registered = True
        return _shared_pool


def _map_in_processes(func: Callable, items: list[Any], n_jobs: int,
                      chunksize: int) -> list[Any]:
    """Run ``func`` over ``items`` in a process pool, preserving order."""
    if _reuse_enabled():
        for attempt in (0, 1):
            pool = _acquire_pool(n_jobs)
            try:
                return list(pool.map(func, items, chunksize=chunksize))
            except (BrokenProcessPool, RuntimeError):
                # A poisoned worker must not take the whole session down; drop
                # the pool and retry once from scratch.
                _shutdown_shared_pool()
                if attempt:
                    raise
    _prepare_workers()
    with ProcessPoolExecutor(max_workers=n_jobs,
                             initializer=_prepare_workers) as executor:
        return list(executor.map(func, items, chunksize=chunksize))


def get_n_jobs(n: int | None = None) -> int:
    """Resolve number of jobs.

    ``None`` -> 1 (explicitly serial), ``-1`` -> the machine worker budget,
    any positive ``n`` is clamped to that budget.
    """
    if n is None:
        return 1
    if n == -1:
        return worker_count()
    return worker_count(n)


def parallel_map(func: Callable, items: list[Any],
                 max_workers: int | None = None,
                 chunksize: int | None = None) -> list[Any]:
    """Execute ``func`` on each item in parallel, preserving input order.

    Falls back to a plain serial loop when the budget is 1 or there is nothing
    to parallelise, which avoids the pool start-up cost for tiny inputs.

    ``chunksize`` batches items per pickle round-trip.  On Windows every worker
    re-imports the caller's module under ``spawn`` (measured ~1.3 s for a
    pandas-touching caller on this box), so a handful of one-item tasks spends
    all its time in pool start-up; batching keeps the ratio sane.
    """
    n_jobs = worker_count(max_workers)
    if n_jobs < 2 or len(items) < 2:
        return [func(item) for item in items]
    if chunksize is None:
        # ~8 batches per worker: enough for load balancing, few enough that
        # pickling and IPC do not dominate.
        chunksize = max(1, len(items) // (n_jobs * 8))
    # executor.map preserves input order; as_completed would scramble it.
    return _map_in_processes(func, items, n_jobs, chunksize)


def _eval_one(item: tuple[str, pd.DataFrame], eval_func: Callable) -> tuple[str, Any]:
    """Module-level helper so the process pool can pickle it (Windows spawn)."""
    name, panel = item
    return name, eval_func(panel)


def parallel_factor_evaluation(factor_panels: dict[str, pd.DataFrame],
                                eval_func: Callable,
                                max_workers: int | None = None) -> dict[str, Any]:
    """Evaluate multiple factors in parallel."""
    items = list(factor_panels.items())
    results = parallel_map(partial(_eval_one, eval_func=eval_func), items, max_workers)
    return dict(results)


def _mine_one(item: tuple[str, Any], mining_func: Callable) -> tuple[str, Any]:
    """Module-level helper so the process pool can pickle it (Windows spawn)."""
    name, panel = item
    return name, mining_func(panel)


def parallel_factor_mining(panels: dict[str, pd.DataFrame],
                           mining_func: Callable,
                           max_workers: int | None = None) -> dict[str, Any]:
    """Run factor mining in parallel across different parameter sets."""
    items = list(panels.items())
    results = parallel_map(partial(_mine_one, mining_func=mining_func), items, max_workers)
    return dict(results)


def parallel_backtest(strategies: list, backtest_func: Callable,
                      max_workers: int | None = None) -> list:
    """Run backtests in parallel."""
    return parallel_map(backtest_func, strategies, max_workers)


def parallel_optimization(param_sets: list, optimize_func: Callable,
                          max_workers: int | None = None) -> list:
    """Run optimization in parallel."""
    return parallel_map(optimize_func, param_sets, max_workers)


def parallelize(func: Callable, items: list, max_workers: int | None = None,
                use_threads: bool = False,
                chunksize: int | None = None) -> list:
    """Generic parallel execution with thread or process pool.

    ``max_workers=None`` means "use the machine budget"; pass ``1`` to force a
    serial run.
    """
    n_jobs = worker_count(max_workers)
    if n_jobs < 2 or len(items) < 2:
        return [func(item) for item in items]
    if chunksize is None:
        chunksize = max(1, len(items) // (n_jobs * 8))
    if use_threads:
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            return list(executor.map(func, items, chunksize=chunksize))
    return _map_in_processes(func, items, n_jobs, chunksize)


@dataclass
class ParallelFactorEvaluator:
    """High-level parallel factor evaluator with progress tracking."""

    eval_func: Callable
    max_workers: int | None = None
    use_threads: bool = False

    def evaluate(self, factor_panels: dict[str, pd.DataFrame]) -> dict[str, Any]:
        """Evaluate all factors in parallel."""
        return parallel_factor_evaluation(factor_panels, self.eval_func, self.max_workers)

    def evaluate_with_progress(self, factor_panels: dict[str, pd.DataFrame],
                                progress_callback: Callable | None = None) -> dict[str, Any]:
        """Evaluate with optional progress callback."""
        items = list(factor_panels.items())
        results = {}
        n_jobs = worker_count(self.max_workers)
        if n_jobs < 2 or len(items) < 2:
            for name, panel in items:
                results[name] = self.eval_func(panel)
            return results
        Executor = ThreadPoolExecutor if self.use_threads else ProcessPoolExecutor
        if self.use_threads:
            executor_kwargs: dict[str, Any] = {}
        else:
            _prepare_workers()
            executor_kwargs = {"initializer": _prepare_workers}
        with Executor(max_workers=n_jobs, **executor_kwargs) as executor:
            futures = {executor.submit(self.eval_func, panel): name for name, panel in items}
            for i, future in enumerate(as_completed(futures)):
                name = futures[future]
                results[name] = future.result()
                if progress_callback:
                    progress_callback(i + 1, len(items), name)
        return results
