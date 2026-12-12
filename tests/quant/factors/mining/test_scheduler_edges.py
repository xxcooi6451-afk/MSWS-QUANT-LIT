"""Scheduler planning and revalidation edge paths.

Covers the no-factor / archived branches of ``next_due_time``, the p-value
guards, the index-resolution fallbacks, and the ``run_cycle`` paths where no
data (or a failing provider) is supplied.
"""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import contextlib

from quant.factors.mining.factor_library import (
    FactorCategory,
    FactorFormula,
    FactorLineage,
    FactorMetrics,
    FactorParams,
    FactorRecord,
    FactorStatus,
    FactorStorage,
)
from quant.factors.mining.factor_library.scheduler import (
    FactorMaintenanceScheduler,
    RevalidationConfig,
)

_WS_TMP = Path(__file__).resolve().parents[4] / ".test_artifacts"
_counter = {"n": 3000}


@pytest.fixture
def tmp_storage():
    _WS_TMP.mkdir(parents=True, exist_ok=True)
    _counter["n"] += 1
    db = _WS_TMP / ("sched_%d.db" % _counter["n"])
    storage = FactorStorage(str(db))
    yield storage
    storage.close()
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            with contextlib.suppress(OSError):
                p.unlink()


def _record(tag: str = "close") -> FactorRecord:
    rec = FactorRecord(
        name=f"sched_{tag}",
        formula=FactorFormula(expression=f"(neg {tag})"),
        params=FactorParams(template_name="custom", template_params={}),
        lineage=FactorLineage(source="unit_test", generation=1, search_id="s1"),
        category=FactorCategory.MOMENTUM,
        metrics=FactorMetrics(icir=0.3, stability=0.6, p_value=0.02),
    )
    rec.update_status()
    return rec


# --- planning --------------------------------------------------------------


def test_next_due_time_is_none_without_factors(tmp_storage):
    assert FactorMaintenanceScheduler(tmp_storage).next_due_time() is None


def test_next_due_time_skips_archived_factors(tmp_storage):
    active = _record("active")
    archived = _record("archived")
    archived.status = FactorStatus.ARCHIVED
    tmp_storage.save(active)
    tmp_storage.save(archived)

    scheduler = FactorMaintenanceScheduler(
        tmp_storage, RevalidationConfig(interval_days=10))

    expected = (active.last_validated or active.created_at) + timedelta(days=10)
    assert scheduler.next_due_time() == expected


# --- p-value guard ---------------------------------------------------------


def test_p_value_guard_rejects_tiny_or_null_samples():
    p_value = FactorMaintenanceScheduler._p_value_from_report

    assert p_value(SimpleNamespace(t_stat=2.0, n_periods=2)) == 1.0
    assert p_value(SimpleNamespace(t_stat=0.0, n_periods=30)) == 1.0


def test_p_value_guard_computes_two_sided_probability():
    p = FactorMaintenanceScheduler._p_value_from_report(
        SimpleNamespace(t_stat=2.5, n_periods=30))
    assert 0.0 < p < 0.05


# --- index resolution ------------------------------------------------------


def test_resolve_index_prefers_a_pandas_index():
    idx = pd.date_range("2021-01-01", periods=5)
    got = FactorMaintenanceScheduler._resolve_index(
        {"close": pd.Series([1.0, 2, 3, 4, 5], index=idx)},
        pd.Series([0.0] * 5))
    assert list(got) == list(idx)


def test_resolve_index_falls_back_to_forward_returns_index():
    fwd = pd.Series([0.0] * 4, index=pd.date_range("2021-01-01", periods=4))
    got = FactorMaintenanceScheduler._resolve_index({"close": np.arange(4.0)}, fwd)
    assert list(got) == list(fwd.index)


def test_resolve_index_uses_range_index_when_lengths_differ():
    fwd = pd.Series([0.0] * 3, index=pd.date_range("2021-01-01", periods=3))
    got = FactorMaintenanceScheduler._resolve_index({"close": np.arange(7.0)}, fwd)
    assert list(got) == list(range(7))


def test_resolve_index_skips_values_without_a_length():
    fwd = pd.Series([0.0] * 3, index=pd.date_range("2021-01-01", periods=3))
    got = FactorMaintenanceScheduler._resolve_index(
        {"scalar": 5, "close": np.arange(3.0)}, fwd)
    assert list(got) == list(fwd.index)


# --- metric recomputation --------------------------------------------------


def test_compute_metrics_returns_none_for_a_tiny_sample(tmp_storage):
    scheduler = FactorMaintenanceScheduler(tmp_storage)
    idx = pd.RangeIndex(5)
    out = scheduler._compute_metrics(
        _record("tiny"),
        {"close": pd.Series(np.arange(5.0), index=idx)},
        pd.Series(np.arange(5.0) / 100.0, index=idx),
    )
    assert out is None


# --- run_cycle without data ------------------------------------------------


def test_run_cycle_reports_when_no_data_is_supplied(tmp_storage):
    scheduler = FactorMaintenanceScheduler(tmp_storage)

    report = scheduler.run_cycle(force=True)

    assert "no data supplied" in report.errors
    assert scheduler.last_report is report


def test_run_cycle_records_a_failing_provider(tmp_storage):
    scheduler = FactorMaintenanceScheduler(tmp_storage)

    def boom():
        raise RuntimeError("nope")

    scheduler._provider = boom
    report = scheduler.run_cycle(force=True)

    assert any("provider: nope" in e for e in report.errors)
