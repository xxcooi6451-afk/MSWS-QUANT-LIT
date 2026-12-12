"""Generation-level progress must reach the caller's callback.

A GP run can take minutes; without this the HTTP task sits at 30% for the
whole search.  The chain is: ``AutoMiningPipeline`` -> ``GPv2UnifiedSearch``
-> ``GPv2Search.fit`` -> callback.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _panel(n_days: int = 120, n_assets: int = 12, seed: int = 3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    assets = [f"S{i:03d}" for i in range(n_assets)]
    close = pd.DataFrame(
        100.0 * np.cumprod(1 + rng.standard_normal((n_days, n_assets)) * 0.01,
                           axis=0),
        index=dates, columns=assets)
    volume = pd.DataFrame(
        rng.integers(100_000, 500_000, (n_days, n_assets)),
        index=dates, columns=assets)
    return {"close": close, "volume": volume}, close.pct_change(5).shift(-5)


def _config(tmp_path: Path):
    from quant.factors.mining.factor_library.auto_mining import MiningConfig

    return MiningConfig(
        population_size=8,
        max_generations=3,
        max_depth=3,
        n_jobs=1,
        random_state=7,
        extended_metrics=False,
        enable_checkpoint=False,
        max_factors_per_run=2,
        db_path=str(tmp_path / "library.db"),
        results_dir=str(tmp_path / "results"),
    )


def _run_with_callback(tmp_path, callback):
    from quant.factors.mining.factor_library.auto_mining import (
        AutoMiningPipeline,
    )

    panel, forward = _panel()
    config = _config(tmp_path)
    pipeline = AutoMiningPipeline(config)
    pipeline.progress_callback = callback
    try:
        task = pipeline.create_task(panel, forward, config)
        pipeline.run_task(task.task_id)
        return task
    finally:
        pipeline.close()


def test_every_generation_is_reported(tmp_path):
    seen: list[tuple[int, int]] = []
    _run_with_callback(tmp_path, lambda generation, total: seen.append(
        (generation, total)))

    assert seen, "the GP search never reported progress"
    assert seen == sorted(seen), "generations must arrive in order"
    assert [generation for generation, _ in seen] == [0, 1, 2]
    assert {total for _, total in seen} == {3}


def test_a_broken_callback_does_not_kill_the_search(tmp_path):
    calls = {"count": 0}

    def _explode(generation, total):
        calls["count"] += 1
        raise RuntimeError("reporter is broken")

    task = _run_with_callback(tmp_path, _explode)

    assert calls["count"] >= 1, "the callback was never invoked"
    assert getattr(task, "status", None) == "completed"


def test_no_callback_is_still_fine(tmp_path):
    task = _run_with_callback(tmp_path, None)
    assert getattr(task, "status", None) == "completed"
