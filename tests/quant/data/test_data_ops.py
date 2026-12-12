"""Data-ops contracts for plan 5.3: retry, freshness reporting, quarantine."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.common import monitoring
from quant.data.incremental_updater import (
    AdjustType,
    DataFrequency,
    DataQualityChecker,
    IncrementalUpdater,
    UpdateStatus,
    UpdateTask,
)


def _frame(n: int = 5, start: str = "2026-01-01") -> pd.DataFrame:
    index = pd.date_range(start, periods=n, freq="D")
    base = np.linspace(10.0, 11.0, n)
    return pd.DataFrame(
        {
            "open": base,
            "high": base + 0.2,
            "low": base - 0.2,
            "close": base,
            "volume": np.full(n, 1000.0),
        },
        index=index,
    )


def _task(symbol: str = "600519") -> UpdateTask:
    return UpdateTask(
        symbol=symbol,
        provider="fake",
        frequency=DataFrequency.DAILY,
        adjust=AdjustType.FORWARD,
        start_date="2026-01-01",
        end_date="2026-01-10",
    )


class _FlakyProvider:
    """Fails ``fail_times`` times, then returns a frame."""

    def __init__(self, fail_times: int = 1):
        self.fail_times = fail_times
        self.calls = 0

    def get_bars(self, symbols, start, end, frequency, adjust):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("provider down")
        return {symbols[0]: _frame()}


class _FakeCache:
    def __init__(self):
        self.writes = []

    def write_bars(self, mapping, frequency, adjust):
        self.writes.append(mapping)
        return dict.fromkeys(mapping, True)


# -- retry -------------------------------------------------------------------


def test_fetch_retries_then_succeeds():
    provider = _FlakyProvider(fail_times=2)
    updater = IncrementalUpdater(
        {"fake": provider}, _FakeCache(), max_attempts=3, backoff_base=0.0
    )
    task = _task()
    result = updater._fetch_with_retry(provider, task)
    assert "600519" in result
    assert task.attempts == 3
    assert provider.calls == 3


def test_fetch_raises_after_exhausting_attempts():
    provider = _FlakyProvider(fail_times=99)
    updater = IncrementalUpdater(
        {"fake": provider}, _FakeCache(), max_attempts=2, backoff_base=0.0
    )
    task = _task()
    with pytest.raises(RuntimeError):
        updater._fetch_with_retry(provider, task)
    assert task.attempts == 2


def test_run_incremental_update_recovers_with_retry():
    provider = _FlakyProvider(fail_times=1)
    cache = _FakeCache()
    updater = IncrementalUpdater(
        {"fake": provider}, cache, max_attempts=3, backoff_base=0.0
    )
    task = _task()
    result = updater.run_incremental_update([task])

    assert task.status is UpdateStatus.COMPLETED
    assert task.attempts == 2
    assert result.successful == 1 and result.failed == 0
    assert result.success_rate == pytest.approx(1.0)
    assert result.total_rows_added == len(_frame())
    assert cache.writes

    # a successful incremental write publishes freshness automatically
    text = monitoring.get_metrics().decode("utf-8", "replace")
    assert 'data_freshness_seconds{dataset="fake:600519"}' in text


def test_run_incremental_update_fails_after_retries():
    provider = _FlakyProvider(fail_times=99)
    updater = IncrementalUpdater(
        {"fake": provider}, _FakeCache(), max_attempts=2, backoff_base=0.0
    )
    task = _task()
    result = updater.run_incremental_update([task])
    assert task.status is UpdateStatus.FAILED
    assert "provider down" in (task.error or "")
    assert result.failed == 1


# -- freshness ---------------------------------------------------------------


def test_freshness_reports_age_and_sla_breach():
    frame = _frame()
    as_of = pd.Timestamp(frame.index[-1]) + pd.Timedelta(hours=2)
    age = DataQualityChecker.freshness(frame, as_of=as_of)
    assert age == pytest.approx(7200.0)

    report = DataQualityChecker.report_freshness(
        "unit_bars", frame, as_of=as_of, sla_seconds=3600
    )
    assert report["is_fresh"] is False
    assert report["age_seconds"] == pytest.approx(7200.0)

    text = monitoring.get_metrics().decode("utf-8", "replace")
    assert 'data_freshness_seconds{dataset="unit_bars"}' in text
    assert 'data_quality_issues_total{dataset="unit_bars",kind="stale_data"}' in text


def test_freshness_is_fresh_within_sla():
    frame = _frame()
    as_of = pd.Timestamp(frame.index[-1]) + pd.Timedelta(minutes=5)
    report = DataQualityChecker.report_freshness(
        "unit_bars_ok", frame, as_of=as_of, sla_seconds=3600
    )
    assert report["is_fresh"] is True


def test_freshness_of_empty_frame_is_infinite():
    assert DataQualityChecker.freshness(_frame().iloc[0:0]) == float("inf")


# -- quarantine --------------------------------------------------------------


@pytest.fixture()
def quarantine_dir():
    root = Path(__file__).resolve().parent / "_quarantine_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def test_quarantine_splits_bad_rows_with_reasons(quarantine_dir):
    frame = _frame(n=5)
    frame.iloc[0, frame.columns.get_loc("volume")] = -1.0   # negative volume
    frame.iloc[1, frame.columns.get_loc("close")] = np.nan  # null
    frame.iloc[2, frame.columns.get_loc("high")] = 1.0      # high < low
    frame = pd.concat([frame, frame.iloc[[3]]])             # duplicate index

    report = DataQualityChecker.quarantine(
        frame, dataset="unit_bad", output_dir=quarantine_dir
    )
    assert len(report["quarantined"]) >= 3
    assert "negative_volume" in report["reasons"]
    assert "null_value" in report["reasons"]
    assert "high_lt_low" in report["reasons"]
    assert "duplicate_index" in report["reasons"]
    assert "quarantine_reason" in report["quarantined"].columns
    assert len(report["clean"]) + len(report["quarantined"]) == len(frame)
    assert report["path"] is not None and report["path"].exists()

    text = monitoring.get_metrics().decode("utf-8", "replace")
    assert 'kind="negative_volume"' in text


def test_quarantine_clean_frame_has_no_quarantine():
    report = DataQualityChecker.quarantine(_frame(), dataset="unit_clean")
    assert report["reasons"] == {}
    assert len(report["quarantined"]) == 0
    assert len(report["clean"]) == len(_frame())
    assert report["path"] is None


def test_quarantine_missing_column_quarantines_everything():
    frame = _frame().drop(columns=["volume"])
    report = DataQualityChecker.quarantine(frame, dataset="unit_missing")
    assert len(report["clean"]) == 0
    assert len(report["quarantined"]) == len(frame)
    assert any(k.startswith("missing_column:") for k in report["reasons"])


def test_quarantine_outlier_detection_is_opt_in():
    frame = _frame(n=30)
    frame.iloc[-1, frame.columns.get_loc("close")] = 1_000_000.0
    without = DataQualityChecker.quarantine(frame, dataset="unit_outlier_off")
    with_outliers = DataQualityChecker.quarantine(
        frame, dataset="unit_outlier_on", quarantine_outliers=True
    )
    assert "close_outlier" not in without["reasons"]
    assert "close_outlier" in with_outliers["reasons"]


# -- contract enforcement in the cache write path ----------------------------


def _bad_bars() -> pd.DataFrame:
    """OHLCV frame missing the ``volume`` column (contract violation)."""
    frame = _frame(n=3)
    return frame.drop(columns=["volume"])


def test_cache_contract_gate_rejects_violations_when_enabled(quarantine_dir):
    from quant.data.providers.local_cache import CacheConfig, LocalCacheProvider

    provider = LocalCacheProvider(
        CacheConfig(root_path=quarantine_dir, parquet=False, enforce_contract=True)
    )
    provider.connect()

    results = provider.write_bars({"600519": _bad_bars()})
    assert results["600519"] is False
    assert "600519" in provider.contract_violations
    assert any(
        "missing required column: volume" in problem
        for problem in provider.contract_violations["600519"]
    )
    assert not (quarantine_dir / "600519.csv").exists()

    text = monitoring.get_metrics().decode("utf-8", "replace")
    assert 'kind="contract_violation"' in text


def test_cache_contract_gate_allows_writes_when_disabled(quarantine_dir):
    from quant.data.providers.local_cache import CacheConfig, LocalCacheProvider

    provider = LocalCacheProvider(
        CacheConfig(root_path=quarantine_dir, parquet=False, enforce_contract=False)
    )
    provider.connect()

    results = provider.write_bars({"600519": _bad_bars()})
    assert results["600519"] is True
    assert provider.contract_violations == {}


def test_cache_contract_gate_follows_feature_flag(quarantine_dir, monkeypatch):
    from quant.config.feature_flags import env_var_for
    from quant.data.providers.local_cache import CacheConfig, LocalCacheProvider

    monkeypatch.setenv(env_var_for("data.enforce_contract"), "1")
    provider = LocalCacheProvider(
        CacheConfig(root_path=quarantine_dir, parquet=False)  # enforce_contract=None
    )
    provider.connect()
    assert provider.write_bars({"600519": _bad_bars()})["600519"] is False

    monkeypatch.setenv(env_var_for("data.enforce_contract"), "0")
    provider2 = LocalCacheProvider(CacheConfig(root_path=quarantine_dir, parquet=False))
    provider2.connect()
    assert provider2.write_bars({"600519": _bad_bars()})["600519"] is True
