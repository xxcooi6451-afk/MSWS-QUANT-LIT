"""End-to-end orchestration of AutoMiningPipeline.run_task.

``_run_search`` is stubbed so the rest of the chain (validate -> correct ->
score -> dedup -> store -> task bookkeeping) actually runs. Validation
thresholds are loosened on purpose: the point here is the orchestration, not the
statistics.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quant.factors.mining.factor_library.auto_mining import (
    AutoMiningPipeline,
    MiningConfig,
    MiningTask,
)


def _panel(n_days: int = 160, n_assets: int = 12, seed: int = 1):
    rng = np.random.RandomState(seed)
    index = pd.date_range("2021-01-01", periods=n_days, freq="D")
    columns = ["A%02d" % i for i in range(n_assets)]
    close = pd.DataFrame(
        np.cumprod(1 + rng.randn(n_days, n_assets) * 0.02, axis=0) * 50,
        index=index, columns=columns)
    volume = pd.DataFrame(
        rng.randint(100_000, 500_000, (n_days, n_assets)),
        index=index, columns=columns)
    return close, volume, close.pct_change(5).shift(-5)


@pytest.fixture
def pipeline(tmp_path):
    pipe = AutoMiningPipeline(MiningConfig(
        db_path=str(tmp_path / "run.db"),
        results_dir=str(tmp_path / "results"),
        extended_metrics=False,
        enable_dedup=False,
        correction_method="none",
        enable_checkpoint=False,
        min_is_icir=-99.0,
        min_oos_icir=-99.0,
        entry_p_value=99.0,
    ))
    yield pipe
    pipe.close()


def _candidate(expression: str = "(neg (ts_mean_20 close))") -> SimpleNamespace:
    return SimpleNamespace(
        expression=expression,
        icir=0.5, stability=0.6, decay=0.5, turnover=0.3,
        fitness=(0.5, 0.6, 0.5, 0.3),
    )


def _task(pipeline, expression: str = "(neg (ts_mean_20 close))") -> MiningTask:
    close, volume, forward = _panel()
    return MiningTask(
        config=pipeline.config,
        panel={"close": close, "volume": volume},
        forward_returns=forward,
    )


def test_run_task_walks_the_whole_chain(pipeline, monkeypatch):
    task = _task(pipeline)
    pipeline._tasks[task.task_id] = task
    monkeypatch.setattr(pipeline, "_run_search", lambda _task: [_candidate()])

    out = pipeline.run_task(task.task_id)

    assert out.status == "completed"
    assert out.error_message == ""
    # 搜索提出的原始候选要留痕（该字段曾长期为空，却被写进任务记录）
    assert out.discovered_factors == ["(neg (ts_mean_20 close))"]
    assert out.stored_factors, "the candidate should have been stored"
    assert out.validated_factors == out.stored_factors
    assert out.started_at is not None and out.completed_at is not None
    # The task record is persisted on completion.
    saved = Path(pipeline.config.results_dir) / (f"task_{task.task_id}.json")
    assert saved.exists()


def test_run_task_marks_failure_and_reraises(pipeline, monkeypatch):
    task = _task(pipeline)
    pipeline._tasks[task.task_id] = task

    def boom(_task):
        raise RuntimeError("search exploded")

    monkeypatch.setattr(pipeline, "_run_search", boom)

    with pytest.raises(RuntimeError, match="search exploded"):
        pipeline.run_task(task.task_id)

    assert task.status == "failed"
    assert task.error_message == "search exploded"
    assert task.completed_at is not None


def test_run_task_rejects_an_unknown_task(pipeline):
    with pytest.raises(ValueError, match="Task not found"):
        pipeline.run_task("nope")


def test_run_task_async_submits_without_blocking(pipeline, monkeypatch):
    task = _task(pipeline)
    pipeline._tasks[task.task_id] = task
    monkeypatch.setattr(pipeline, "_run_search", lambda _task: [])

    returned = pipeline.run_task(task.task_id, async_mode=True)
    assert returned is task

    # Drain the executor so no worker thread outlives the test.
    if pipeline._executor is not None:
        pipeline._executor.shutdown(wait=True)
        pipeline._executor = None
    assert task.status in ("running", "completed")
