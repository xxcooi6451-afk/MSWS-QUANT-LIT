"""Benchmark the GP v2.0 evaluation paths.

Measures, on a synthetic panel:
  1. VectorizedEvaluator throughput (factors/sec) for IC / ICIR
  2. LRU cache effect on repeated evaluation of the same factor set
  3. Extended-metrics overhead per factor

Usage:
    python scripts/bench_factor_gp_v2.py [n_days] [n_assets] [n_factors]

Output is a Markdown table suitable for docs/audit/FACTOR_PERF_BENCHMARK.md.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def make_panel(n_days: int, n_assets: int, seed: int = 42):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    assets = [f"A{i:04d}" for i in range(n_assets)]
    prices = np.cumprod(1 + rng.randn(n_days, n_assets) * 0.02, axis=0) * 100
    close = pd.DataFrame(prices, index=dates, columns=assets)
    volume = pd.DataFrame(
        rng.randint(100_000, 1_000_000, (n_days, n_assets)), index=dates, columns=assets
    )
    fwd = close.pct_change(5).shift(-5)
    return close, volume, fwd


def bench_vectorized(n_days, n_assets, n_factors, jobs=1):
    from quant.factors.mining.gp_v2.evaluation.vectorized_eval import (
        VectorizedConfig,
        VectorizedEvaluator,
    )

    close, volume, fwd = make_panel(n_days, n_assets)
    cfg = VectorizedConfig(n_jobs=jobs, use_cache=False, use_disk_cache=False)
    ev = VectorizedEvaluator(cfg)
    ev.set_data(close, fwd)

    windows = [5, 10, 20, 30, 60]
    exprs, funcs = [], []
    for i in range(n_factors):
        w = windows[i % len(windows)]
        exprs.append(f"ma_{w}_{i}")
        funcs.append(lambda panel, w=w: panel.rolling(w).mean().values)

    t0 = time.perf_counter()
    results = ev.evaluate_batch(exprs, funcs)
    elapsed = time.perf_counter() - t0
    ok = sum(1 for r in results.values() if "error" not in r)
    return {
        "elapsed": elapsed,
        "throughput": n_factors / elapsed if elapsed else 0.0,
        "per_factor_ms": elapsed / n_factors * 1000 if n_factors else 0.0,
        "ok": ok,
        "n": n_factors,
        "jobs": jobs,
    }


def bench_parallel(n_days, n_assets, n_factors, jobs=None):
    """单线程 vs 多线程吞吐对比（VectorizedEvaluator 走 ThreadPoolExecutor）。"""
    if jobs is None:
        jobs = min(4, os.cpu_count() or 1)
    serial = bench_vectorized(n_days, n_assets, n_factors, jobs=1)
    parallel = bench_vectorized(n_days, n_assets, n_factors, jobs=jobs)
    speedup = (
        parallel["throughput"] / serial["throughput"] if serial["throughput"] else 0.0
    )
    return {"serial": serial, "parallel": parallel, "speedup": speedup}


def probe_ray():
    """Ray 路径可用性探针：不可用时必须显式报错，而不是静默降级。"""
    from quant.factors.mining.gp_v2.distributed.ray_backend import (
        RAY_AVAILABLE,
        create_ray_backend,
    )

    if not RAY_AVAILABLE:
        try:
            create_ray_backend()
        except RuntimeError as exc:
            return {"available": False, "error": str(exc)[:80]}
        return {"available": False, "error": "未抛错（不符合预期）"}
    return {"available": True, "error": None}


def bench_cache(n_days, n_assets, n_factors):
    from quant.factors.mining.gp_v2.evaluation.vectorized_eval import (
        VectorizedConfig,
        VectorizedEvaluator,
    )

    close, volume, fwd = make_panel(n_days, n_assets)
    cfg = VectorizedConfig(
        n_jobs=1, use_cache=True, cache_size=10000, use_disk_cache=False
    )
    ev = VectorizedEvaluator(cfg)
    ev.set_data(close, fwd)

    windows = [5, 10, 20, 30, 60]
    exprs, funcs = [], []
    for i in range(n_factors):
        w = windows[i % len(windows)]
        exprs.append(f"ma_{w}_{i}")
        funcs.append(lambda panel, w=w: panel.rolling(w).mean().values)

    # cold
    t0 = time.perf_counter()
    ev.evaluate_batch(exprs, funcs)
    cold = time.perf_counter() - t0
    # hot (same factors again -> should hit the cache)
    t0 = time.perf_counter()
    ev.evaluate_batch(exprs, funcs)
    hot = time.perf_counter() - t0
    stats = ev.get_stats().get("cache", {})
    return {
        "cold": cold,
        "hot": hot,
        "speedup": (cold / hot) if hot else float("inf"),
        "stats": stats,
    }


def bench_extended(n_days, n_assets, n_factors):
    from quant.factors.mining.factor_library.auto_mining import (
        AutoMiningPipeline,
        MiningConfig,
    )

    close, volume, fwd = make_panel(n_days, n_assets)
    panel = {"close": close, "volume": volume}
    # Use a workspace-local scratch dir: the system temp may be restricted.
    tmp = REPO_ROOT / ".bench_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    pipe = AutoMiningPipeline(
        MiningConfig(
            db_path=str(tmp / "l.db"), results_dir=str(tmp / "r")
        )
    )
    try:
        exprs = [f"(neg (ts_mean_{5 + 5 * i} close))" for i in range(n_factors)]
        index = close.index
        fd = pipe._get_factor_data(panel, index)
        series_map = {}
        for e in exprs:
            s = pipe._series_for(e, fd)
            if s is not None:
                series_map[e[:32]] = s
        cp = pd.DataFrame(series_map)

        t0 = time.perf_counter()
        done = 0
        # 与 AutoMiningPipeline._score_and_grade 保持一致：滚动 β 面板整批
        # 只算一次（它只依赖收益面板），否则基准会高估单因子成本。
        from quant.factors.mining.gp_v2.extended_eval import rolling_beta_panel

        beta_cache = rolling_beta_panel(fwd)
        for e in exprs:
            ext = pipe._compute_extended_metrics(
                e,
                panel,
                fwd,
                index,
                crowding_panel=cp,
                factor_name=e[:32],
                beta_cache=beta_cache,
            )
            if ext:
                done += 1
        elapsed = time.perf_counter() - t0
        return {
            "elapsed": elapsed,
            "per_factor_ms": elapsed / n_factors * 1000 if n_factors else 0.0,
            "factors_ok": done,
            "n": n_factors,
        }
    finally:
        pipe.close()
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)


def main():
    n_days = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    n_assets = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    n_factors = int(sys.argv[3]) if len(sys.argv) > 3 else 100

    print("# GP v2.0 factor evaluation benchmark")
    print()
    print(f"Panel: {n_days} days x {n_assets} assets, {n_factors} factors")
    print()

    v = bench_vectorized(n_days, n_assets, n_factors)
    print("## VectorizedEvaluator (no cache)")
    print()
    print("- elapsed: {:.2f}s".format(v["elapsed"]))
    print("- throughput: {:.1f} factors/sec".format(v["throughput"]))
    print("- per factor: {:.1f} ms".format(v["per_factor_ms"]))
    print(f"- succeeded: {v['ok']}/{v['n']}")
    print()

    c = bench_cache(n_days, n_assets, n_factors)
    print("## LRU cache effect")
    print()
    print("- cold: {:.2f}s".format(c["cold"]))
    print("- hot: {:.2f}s".format(c["hot"]))
    print("- speedup: {:.2f}x".format(c["speedup"]))
    print("- cache stats: {}".format(c["stats"]))
    print()

    e = bench_extended(n_days, n_assets, min(n_factors, 20))
    print("## Extended metrics (tiered/tail/beta/capacity/crowding)")
    print()
    print("- elapsed: {:.2f}s".format(e["elapsed"]))
    print("- per factor: {:.1f} ms".format(e["per_factor_ms"]))
    print(f"- computed: {e['factors_ok']}/{e['n']}")
    print()

    p = bench_parallel(n_days, n_assets, n_factors)
    print("## Parallel scaling (ThreadPoolExecutor)")
    print()
    print("- serial (n_jobs=1): {:.1f} factors/sec".format(p["serial"]["throughput"]))
    print(
        f"- parallel (n_jobs={p['parallel']['jobs']}): "
        f"{p['parallel']['throughput']:.1f} factors/sec"
    )
    print("- speedup: {:.2f}x".format(p["speedup"]))
    print()

    r = probe_ray()
    print("## Ray path")
    print()
    print("- ray available: {}".format(r["available"]))
    if r["error"]:
        print("- fallback behavior: {}".format(r["error"]))


if __name__ == "__main__":
    main()
