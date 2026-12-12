"""Measure the machine-adaptive parallel runtime on this box.

Evidence script for ``quant.common.runtime_profile``:

1. Pure-Python CPU-bound work, serial vs the resolved worker budget.
2. A numpy workload with BLAS pinned to one thread versus all cores.

The work functions are module-level on purpose: ``ProcessPoolExecutor`` uses
``spawn`` on Windows and cannot pickle closures defined in ``__main__``.

Usage::

    python scripts/bench_parallel_runtime.py
    python scripts/bench_parallel_runtime.py --tasks 64 --size 200000
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant.common.runtime_profile import (
    apply_thread_env,
    describe_runtime,
    worker_count,
)
from quant.factors_zoo.evaluation import parallel as parallel_mod


def cpu_bound(task_id: int, size: int) -> float:
    """Deterministic pure-Python workload; no numpy, no BLAS, no IO."""
    acc = 0.0
    x = task_id + 1
    for i in range(size):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        acc += math.sqrt(x) / (i + 1)
    return acc


def _task(payload: tuple[int, int]) -> float:
    task_id, size = payload
    return cpu_bound(task_id, size)


def run_serial(tasks: list[tuple[int, int]]) -> tuple[float, list[float]]:
    start = time.perf_counter()
    results = [_task(t) for t in tasks]
    return time.perf_counter() - start, results


def run_parallel(
    tasks: list[tuple[int, int]], workers: int
) -> tuple[float, list[float]]:
    start = time.perf_counter()
    results = parallel_mod.parallel_map(_task, tasks, max_workers=workers)
    return time.perf_counter() - start, results


def numpy_workload(size: int) -> float:
    """A dense BLAS-heavy op to show the effect of BLAS thread pinning."""
    import numpy as np

    rng = np.random.default_rng(12345)
    a = rng.standard_normal((size, size))
    b = rng.standard_normal((size, size))
    return float(np.linalg.norm(a @ b))


def _numpy_task(size: int) -> float:
    return numpy_workload(size)


def bench_blas(size: int, threads: int) -> float:
    os.environ["VIBE_BLAS_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    start = time.perf_counter()
    parallel_mod.parallel_map(_numpy_task, [size], max_workers=1)
    return time.perf_counter() - start


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=32)
    parser.add_argument("--size", type=int, default=120000)
    parser.add_argument("--matrix", type=int, default=400)
    parser.add_argument("--skip-blas", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    args = parser.parse_args()

    print("=" * 68)
    print("Vibe-Trading parallel runtime benchmark")
    print("=" * 68)
    print(f"python : {platform.python_version()} ({platform.python_implementation()})")
    print(f"os     : {platform.system()} {platform.release()}")
    print(f"cpu    : {platform.processor() or 'unknown'}  logical={os.cpu_count()}")
    print(f"profile: {describe_runtime()}")
    print()

    tasks = [(i, args.size) for i in range(args.tasks)]
    workers = worker_count()

    serial_time, serial_results = run_serial(tasks)
    parallel_time, _ = run_parallel(tasks, workers)
    parallel_time2, parallel_results2 = run_parallel(tasks, workers)

    ok = all(
        abs(a - b) < 1e-6
        for a, b in zip(serial_results, parallel_results2, strict=False)
    )

    print("[1] pure-Python CPU-bound")
    print(f"    tasks          : {args.tasks}, per-task iterations: {args.size}")
    print(f"    workers        : {workers}")
    print(f"    serial         : {serial_time:8.3f} s")
    print(
        f"    parallel cold  : {parallel_time:8.3f} s  ({serial_time / parallel_time:5.2f}x)"
    )
    print(
        f"    parallel warm  : {parallel_time2:8.3f} s  ({serial_time / parallel_time2:5.2f}x)"
    )
    print(f"    result match   : {'YES' if ok else 'NO'}")
    print()

    if not args.skip_sweep:
        print("[2] crossover sweep - where does the process pool start to pay?")
        print(
            f"    {'iterations':>10} {'serial':>9} {'parallel':>9} {'speedup':>8}  verdict"
        )
        for size in (3_000, 12_000, 48_000, 120_000, 400_000):
            sweep = [(i, size) for i in range(args.tasks)]
            s_time, s_ref = run_serial(sweep)
            # One warm run so the comparison is steady-state, not start-up.
            run_parallel(sweep, workers)
            p_time, p_ref = run_parallel(sweep, workers)
            speedup = s_time / p_time
            ref_ok = all(abs(a - b) < 1e-6 for a, b in zip(s_ref, p_ref, strict=False))
            verdict = "parallel wins" if speedup > 1.0 else "serial better"
            if not ref_ok:
                verdict = "MISMATCH"
            print(
                f"    {size:>10} {s_time:>8.3f}s {p_time:>8.3f}s "
                f"{speedup:>7.2f}x  {verdict}"
            )
        print()

    if not args.skip_blas:
        print("[3] numpy BLAS workload (single worker process)")
        pinned = bench_blas(args.matrix, threads=1)
        free = bench_blas(args.matrix, threads=os.cpu_count() or 1)
        print(f"    BLAS=1 thread  : {pinned:8.3f} s")
        print(f"    BLAS=all cores : {free:8.3f} s")
        print(f"    pinning ratio  : {free / pinned:5.2f}x")
        print()

    apply_thread_env()
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
