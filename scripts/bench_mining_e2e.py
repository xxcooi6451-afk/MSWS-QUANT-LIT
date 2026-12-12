"""End-to-end timing + peak-memory probe for a real GP v2 mining run.

Uses a synthetic panel so it needs no network or data files.  The numbers it
prints are the input to sizing decisions such as ``MiningConfig.max_workers``
(how many mining tasks may run concurrently inside the 19.5 GB budget).

Usage::

    python scripts/bench_mining_e2e.py
    python scripts/bench_mining_e2e.py --population 60 --generations 8 --assets 60
    python scripts/bench_mining_e2e.py --profile
"""
from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import contextlib

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def build_panel(n_days: int, n_assets: int, seed: int = 7):
    """Synthetic close/volume panel plus a 5-day forward return target."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B")
    assets = [f"S{i:04d}" for i in range(n_assets)]
    returns = rng.standard_normal((n_days, n_assets)) * 0.015
    close = pd.DataFrame(
        100.0 * np.cumprod(1.0 + returns, axis=0), index=dates, columns=assets,
    )
    volume = pd.DataFrame(
        rng.integers(500_000, 5_000_000, (n_days, n_assets)),
        index=dates, columns=assets,
    )
    forward = close.pct_change(5).shift(-5)
    return {"close": close, "volume": volume}, forward


class RssSampler:
    """Sample this process tree's RSS in the background."""

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _rss_mb(self) -> float:
        import psutil

        proc = psutil.Process(os.getpid())
        total = 0
        for child in [proc, *proc.children(recursive=True)]:
            with contextlib.suppress(Exception):
                total += child.memory_info().rss
        return total / 1024**2

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.peak_mb = max(self.peak_mb, self._rss_mb())

    def __enter__(self):
        self.peak_mb = self._rss_mb()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.peak_mb = max(self.peak_mb, self._rss_mb())
        return False


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=400)
    parser.add_argument("--assets", type=int, default=40)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--progress", action="store_true",
                        help="print the per-generation progress a task would report")
    return parser.parse_args(argv)


def _print_header(args: argparse.Namespace) -> None:
    from quant.common.runtime_profile import describe_runtime

    print("=" * 68)
    print("Vibe-Trading GP v2 end-to-end mining bench")
    print("=" * 68)
    print(f"profile  : {describe_runtime()}")
    print(f"panel    : {args.days} days x {args.assets} assets")
    print(f"search   : population={args.population} "
          f"generations={args.generations} depth={args.depth} n_jobs={args.jobs}")
    print()


def _build_config(args: argparse.Namespace, workdir: Path):
    from quant.factors.mining.factor_library.auto_mining import MiningConfig

    return MiningConfig(
        population_size=args.population,
        max_generations=args.generations,
        max_depth=args.depth,
        n_jobs=args.jobs,
        random_state=42,
        extended_metrics=False,       # ~10 s/factor; keep the bench quick
        enable_checkpoint=False,
        db_path=str(workdir / "factor_library.db"),
        results_dir=str(workdir / "results"),
    )


def _progress_pipeline(config):
    """Build the pipeline that reports per-generation progress (``--progress``)."""
    from deploy.http_factor_post_routes import _generation_progress_reporter
    from quant.factors.mining.factor_library.auto_mining import AutoMiningPipeline

    class _Log:
        def update_task(self, task_id, **kwargs):
            print(f"    generation progress -> {kwargs.get('progress')}")

    pipeline = AutoMiningPipeline(config)
    pipeline.progress_callback = _generation_progress_reporter(_Log(), "bench")
    return pipeline


def main() -> int:
    args = _parse_args()

    from quant.factors.mining.factor_library.auto_mining import run_auto_mining

    # NOTE: not tempfile.TemporaryDirectory() - %TEMP% carries restrictive ACLs
    # on this box and sqlite cannot create its file there.
    repo_root = Path(__file__).resolve().parents[1]
    workdir = repo_root / ".bench_tmp" / "mining_e2e"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)

    panel, forward = build_panel(args.days, args.assets)
    _print_header(args)

    try:
        config = _build_config(args, workdir)
        profiler = cProfile.Profile() if args.profile else None
        if profiler:
            profiler.enable()
        pipeline = _progress_pipeline(config) if args.progress else None
        with RssSampler() as sampler:
            started = time.perf_counter()
            if pipeline is None:
                task = run_auto_mining(panel, forward, config)
            else:
                created = pipeline.create_task(panel, forward, config)
                task = pipeline.run_task(created.task_id)
            elapsed = time.perf_counter() - started
        if pipeline is not None:
            pipeline.close()
        if profiler:
            profiler.disable()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    status = getattr(task, "status", "?")
    stored = len(getattr(task, "stored_factors", []) or [])
    print(f"status          : {status}")
    print(f"wall clock      : {elapsed:8.2f} s")
    print(f"peak RSS (tree) : {sampler.peak_mb:8.0f} MB")
    print(f"factors stored  : {stored}")
    if elapsed > 0:
        print(f"throughput      : {args.generations / elapsed * 60:.1f} generations/min")

    if profiler:
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(25)
        print()
        print("--- top cumulative ---")
        print(stream.getvalue())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
