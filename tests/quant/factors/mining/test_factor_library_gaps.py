"""Coverage for factor-library paths the upgrade plan flagged as untested.

`docs/audit/FACTOR_SYSTEM_UPGRADE_PLAN.md` section 0.4 listed three untested
areas: ``reporting.decay_curve``, the scheduler's background start/stop, and
storage concurrency. The first two are exercised here. They live in a separate
module so the main ``test_factor_library.py`` stays untouched.
"""

import sys
import threading
import time
from pathlib import Path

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
    FactorStorage,
)
from quant.factors.mining.factor_library.reporting import FactorReporter
from quant.factors.mining.factor_library.scheduler import FactorMaintenanceScheduler

_WS_TMP = Path(__file__).resolve().parents[4] / ".test_artifacts"
_counter = {"n": 1000}


def _fresh_db_path() -> Path:
    _WS_TMP.mkdir(parents=True, exist_ok=True)
    _counter["n"] += 1
    return _WS_TMP / ("gaps_%d.db" % _counter["n"])


@pytest.fixture
def tmp_storage():
    db = _fresh_db_path()
    storage = FactorStorage(str(db))
    yield storage
    storage.close()
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            with contextlib.suppress(OSError):
                p.unlink()


def _simple_record(tag: str = "close") -> FactorRecord:
    """Build a record whose id derives from ``tag`` (the expression must vary)."""
    rec = FactorRecord(
        name=f"decay_probe_{tag}",
        formula=FactorFormula(expression=f"(neg {tag})"),
        params=FactorParams(template_name="custom", template_params={}),
        lineage=FactorLineage(source="unit_test", generation=1, search_id="s1"),
        category=FactorCategory.MOMENTUM,
        metrics=FactorMetrics(
            icir=0.55, stability=0.75, p_value=0.001,
            decay_auc=0.7, turnover=0.3, composite_score=0.8, grade="A",
        ),
    )
    rec.update_status()
    return rec


# --- reporting.decay_curve -------------------------------------------------


def test_decay_curve_reports_ic_per_lag(tmp_storage):
    rec = _simple_record()
    tmp_storage.save(rec)

    n = 80
    idx = pd.RangeIndex(n)
    close = pd.Series(np.linspace(10.0, 20.0, n), index=idx)
    forward_returns = pd.Series(np.sin(np.linspace(0.0, 3.0, n)) * 0.01, index=idx)

    out = FactorReporter(tmp_storage).decay_curve(
        rec.factor_id, {"close": close}, forward_returns,
        max_lag=5, min_assets=10,
    )

    assert out["factor_id"] == rec.factor_id
    assert out["lags"] == [0, 1, 2, 3, 4, 5]
    assert len(out["ic"]) == len(out["lags"])
    assert all(isinstance(value, float) for value in out["ic"])


def test_decay_curve_drops_lags_below_min_assets(tmp_storage):
    rec = _simple_record()
    tmp_storage.save(rec)

    n = 14
    idx = pd.RangeIndex(n)
    close = pd.Series(np.arange(n, dtype=float), index=idx)
    forward_returns = pd.Series(np.arange(n, dtype=float) / 100.0, index=idx)

    out = FactorReporter(tmp_storage).decay_curve(
        rec.factor_id, {"close": close}, forward_returns,
        max_lag=5, min_assets=10,
    )

    # lag 5 leaves only 9 overlapping pairs, so it has to be dropped.
    assert 5 not in out["lags"]
    assert all(lag <= 4 for lag in out["lags"])


def test_decay_curve_returns_empty_for_unknown_factor(tmp_storage):
    out = FactorReporter(tmp_storage).decay_curve(
        "does-not-exist",
        {"close": pd.Series([1.0, 2.0, 3.0])},
        pd.Series([0.0, 0.0, 0.0]),
    )

    assert out == {"lags": [], "ic": []}


# --- scheduler background mode --------------------------------------------


def test_background_thread_starts_and_stops(tmp_storage):
    scheduler = FactorMaintenanceScheduler(tmp_storage)
    assert scheduler.is_running() is False

    def provider():
        return {}, pd.Series(dtype=float)

    scheduler.start_background(provider, interval_seconds=60)
    try:
        assert scheduler.is_running() is True
        # A second start must reuse the running thread instead of spawning one.
        first = scheduler._thread
        scheduler.start_background(provider, interval_seconds=60)
        assert scheduler._thread is first
    finally:
        scheduler.stop_background(timeout=5.0)

    assert scheduler.is_running() is False
    assert scheduler._thread is None


def test_stop_background_without_start_is_noop(tmp_storage):
    scheduler = FactorMaintenanceScheduler(tmp_storage)
    scheduler.stop_background()  # must not raise
    assert scheduler.is_running() is False


def test_background_run_immediately_executes_a_cycle(tmp_storage):
    scheduler = FactorMaintenanceScheduler(tmp_storage)
    seen = threading.Event()

    def provider():
        seen.set()
        return {}, pd.Series(dtype=float)

    scheduler.start_background(provider, interval_seconds=60, run_immediately=True)
    try:
        assert seen.wait(timeout=5.0), "provider was never called on the first cycle"
        # ``last_report`` is assigned at the end of the cycle, which races with
        # the provider callback, so poll instead of asserting immediately.
        deadline = time.time() + 5.0
        while scheduler.last_report is None and time.time() < deadline:
            time.sleep(0.01)
        assert scheduler.last_report is not None
    finally:
        scheduler.stop_background(timeout=5.0)


# --- storage concurrency ---------------------------------------------------


def test_storage_hands_each_thread_its_own_connection(tmp_storage):
    main_conn = tmp_storage._get_conn()
    seen = {}

    def worker():
        seen["conn"] = tmp_storage._get_conn()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert "conn" in seen
    assert seen["conn"] is not main_conn


def test_concurrent_reads_return_consistent_results(tmp_storage):
    for index in range(5):
        tmp_storage.save(_simple_record("close_%d" % index))

    counts = []
    errors = []

    def worker():
        try:
            counts.append(len(tmp_storage.list_factors(limit=100)))
        except Exception as exc:  # pragma: no cover - only on regression
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(counts) == 4
    assert all(count == 5 for count in counts)


# --- extended-metric gating (M3 throughput) --------------------------------


def _m3_panel(n_days: int = 120, n_assets: int = 30):
    rng = np.random.RandomState(7)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    assets = ["A%03d" % i for i in range(n_assets)]
    close = pd.DataFrame(
        np.cumprod(1 + rng.randn(n_days, n_assets) * 0.02, axis=0) * 100,
        index=dates, columns=assets)
    volume = pd.DataFrame(
        rng.randint(100_000, 1_000_000, (n_days, n_assets)),
        index=dates, columns=assets)
    return close, volume, close.pct_change(5).shift(-5)


def test_core_rank_key_prefers_oos_icir():
    from quant.factors.mining.factor_library.auto_mining import _core_rank_key

    assert _core_rank_key({"oos_icir": -0.4}) == 0.4
    assert _core_rank_key({"icir": 0.3}) == 0.3


def test_extended_metrics_default_keeps_every_candidate():
    from quant.factors.mining.factor_library.auto_mining import MiningConfig

    # 0 means "score every validated candidate", i.e. the historical behaviour.
    assert MiningConfig().extended_metrics_top_n == 0


def test_extended_metrics_top_n_only_scores_the_best_candidates():
    from types import SimpleNamespace

    from quant.factors.mining.factor_library.auto_mining import (
        AutoMiningPipeline,
        MiningConfig,
        MiningTask,
    )

    close, volume, fwd = _m3_panel()
    panel = {"close": close, "volume": volume}
    base = _WS_TMP / "topn"
    base.mkdir(parents=True, exist_ok=True)
    pipe = AutoMiningPipeline(MiningConfig(
        db_path=str(base / "t.db"), results_dir=str(base / "res"),
        extended_metrics=True, extended_metrics_top_n=1))

    calls = []

    def spy(expr, *args, **kwargs):
        calls.append(expr)
        return {"long_short_return": 0.0}

    pipe._compute_extended_metrics = spy
    try:
        def candidate(expr, oos_icir):
            return {
                "expression": expr,
                "passes_validation": True,
                "p_value": 0.01,
                "stability": 0.6,
                "decay": 0.5,
                "turnover": 0.3,
                "oos_icir": oos_icir,
                "is_report": SimpleNamespace(
                    ic_mean=0.02, ic_std=0.01, icir=oos_icir, t_stat=2.0),
            }

        factors = [
            candidate("(neg (ts_mean_10 close))", 0.10),
            candidate("(ts_rank_20 close)", 0.90),
            candidate("(neg (ts_mean_20 close))", 0.50),
        ]
        task = MiningTask(config=pipe.config, panel=panel, forward_returns=fwd)
        records = pipe._score_and_grade(task, factors)

        assert len(records) == 3
        # Only the strongest candidate by OOS ICIR pays for the expensive path.
        assert calls == ["(ts_rank_20 close)"]
    finally:
        pipe.close()
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(base / "t.db") + suffix)
            if p.exists():
                with contextlib.suppress(OSError):
                    p.unlink()
