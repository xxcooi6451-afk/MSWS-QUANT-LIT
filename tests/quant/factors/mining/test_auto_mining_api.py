"""AutoMiningPipeline storage and task-registry API paths.

These entry points (store / task bookkeeping / revalidation / accessors) are what
callers actually touch, and none of them had coverage.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quant.factors.mining.factor_library import (
    FactorCategory,
    FactorFormula,
    FactorLineage,
    FactorMetrics,
    FactorParams,
    FactorRecord,
)
from quant.factors.mining.factor_library.auto_mining import (
    AutoMiningPipeline,
    MiningConfig,
    MiningTask,
)


def _record(tag: str = "close") -> FactorRecord:
    rec = FactorRecord(
        name=f"api_{tag}",
        formula=FactorFormula(expression=f"(neg {tag})"),
        params=FactorParams(template_name="custom", template_params={}),
        lineage=FactorLineage(source="unit_test", generation=1, search_id="s1"),
        category=FactorCategory.MOMENTUM,
        metrics=FactorMetrics(icir=0.4, stability=0.6, p_value=0.02),
    )
    rec.update_status()
    return rec


@pytest.fixture
def pipeline(tmp_path):
    pipe = AutoMiningPipeline(MiningConfig(
        db_path=str(tmp_path / "auto.db"),
        results_dir=str(tmp_path / "results"),
        extended_metrics=False))
    yield pipe
    pipe.close()


def test_store_factors_inserts_then_revalidates(pipeline):
    record = _record()
    task = MiningTask()

    assert pipeline._store_factors(task, [record]) == [record.factor_id]
    assert pipeline.storage.exists(record.factor_id)
    # A fresh insert stores the record as-is.
    assert pipeline.storage.get(record.factor_id).validation_count == 0

    # A new mining result with a development panel appends a fresh version.
    task.panel = {"close": pd.DataFrame([[1.0, 2.0], [2.0, 3.0]])}
    task.forward_returns = pd.DataFrame([[0.01, 0.02], [0.02, 0.01]])
    pipeline._store_factors(task, [record])
    assert len(pipeline.storage.list_factors(limit=100)) == 1
    stored = pipeline.storage.get(record.factor_id)
    assert stored.validation_count == 1
    assert stored.validation_history[-1]["data_fingerprint"]


def test_task_registry_and_record_persistence(pipeline):
    task = MiningTask()
    assert pipeline.get_task(task.task_id) is None

    pipeline._tasks[task.task_id] = task
    assert pipeline.get_task(task.task_id) is task
    assert [t["task_id"] for t in pipeline.list_tasks()] == [task.task_id]

    pipeline._save_task_record(task)
    saved = Path(pipeline.config.results_dir) / (f"task_{task.task_id}.json")
    assert saved.exists()


def test_revalidate_factors_without_panel_is_degraded(pipeline):
    record = _record()
    record.last_validated = None
    pipeline.storage.save(record)

    report = pipeline.revalidate_factors(days=30)

    assert report["checked"] >= 1
    assert report["status"] == "degraded"
    assert report["revalidated"] == 0
    stored = pipeline.storage.get(record.factor_id)
    assert stored.validation_count == 0
    assert stored.validation_history == []


def test_accessors_expose_storage_backed_helpers(pipeline):
    assert pipeline.get_library_stats()["total"] == 0
    assert pipeline.get_reporter().__class__.__name__ == "FactorReporter"
    assert pipeline.get_scheduler().__class__.__name__ == "FactorMaintenanceScheduler"
    assert pipeline.get_strong_factors() == []
    assert pipeline.get_failed_factors() == []
    assert pipeline.get_decayed_factors() == []
