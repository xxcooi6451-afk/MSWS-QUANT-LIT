"""Tests for data providers, incremental updates, and data quality."""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.data.incremental_updater import (
    DataQualityChecker,
    IncrementalUpdater,
    UpdateResult,
)
from quant.data.providers import DataFrequency, ProviderRegistry
from quant.data.providers.local_cache import CacheConfig, LocalCacheProvider


@pytest.fixture
def cache_dir():
    """Workspace-local temp dir (sandbox blocks the system pytest tmp base)."""
    base = Path.cwd() / ".tmp-data-tests"
    base.mkdir(exist_ok=True)
    d = base / uuid.uuid4().hex
    d.mkdir()
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# -- provider registry -------------------------------------------------------

def test_registry_lists_builtin_providers() -> None:
    names = ProviderRegistry.list_providers()
    for expected in ("local_cache", "netease", "sina", "tencent", "tushare", "akshare"):
        assert expected in names


def test_registry_get_and_default() -> None:
    provider = ProviderRegistry.get("local_cache")
    assert provider is not None
    assert provider.name == "local_cache"
    with pytest.raises(ValueError):
        ProviderRegistry.get("does_not_exist")


# -- local cache -------------------------------------------------------------

def _bars(symbol: str, n: int = 30, start: str = "2024-01-02") -> pd.DataFrame:
    dates = pd.date_range(start, periods=n, freq="B")
    base = 100 + np.arange(n, dtype=float)
    return pd.DataFrame({
        "open": base,
        "high": base + 1,
        "low": base - 1,
        "close": base + 0.5,
        "volume": np.full(n, 1_000_000.0),
        "amount": (base + 0.5) * 1_000_000.0,
    }, index=dates)


def test_local_cache_write_and_read_roundtrip(cache_dir: Path) -> None:
    provider = LocalCacheProvider(CacheConfig(root_path=cache_dir))
    provider.connect()
    df = _bars("AAA")
    result = provider.write_bars({"AAA": df})
    assert result["AAA"] is True

    # Rebuild index by reconnecting.
    provider2 = LocalCacheProvider(CacheConfig(root_path=cache_dir))
    provider2.connect()
    out = provider2.get_bars(["AAA"], "2024-01-01", "2024-12-31")
    assert "AAA" in out
    got = out["AAA"]
    assert len(got) == len(df)
    assert np.isclose(got["close"].iloc[-1], df["close"].iloc[-1])


def test_local_cache_incremental_merge(cache_dir: Path) -> None:
    provider = LocalCacheProvider(CacheConfig(root_path=cache_dir))
    provider.connect()
    first = _bars("BBB", n=10, start="2024-01-02")
    provider.write_bars({"BBB": first})

    # Append a second, overlapping+newer chunk.
    second = _bars("BBB", n=10, start="2024-01-10")
    provider.write_bars({"BBB": second})

    out = provider.get_bars(["BBB"], "2024-01-01", "2024-12-31")["BBB"]
    # Deduplicated union: 10 + 10 - overlap(3) = 17 unique business days.
    assert len(out) == len(first.index.union(second.index))
    assert out.index.is_monotonic_increasing


def test_local_cache_stats(cache_dir: Path) -> None:
    provider = LocalCacheProvider(CacheConfig(root_path=cache_dir))
    provider.connect()
    provider.write_bars({"CCC": _bars("CCC")})
    stats = provider.get_cache_stats()
    assert stats["total_symbols"] >= 1


# -- data quality ------------------------------------------------------------

def test_quality_completeness_valid() -> None:
    df = _bars("Q", n=50)
    res = DataQualityChecker.check_completeness(df)
    assert res["is_valid"] is True
    assert res["row_count"] == 50


def test_quality_completeness_flags_issues() -> None:
    df = _bars("Q", n=10).copy()
    df.loc[df.index[0], "close"] = np.nan
    df.loc[df.index[1], "high"] = df.loc[df.index[1], "low"] - 5  # high < low
    res = DataQualityChecker.check_completeness(df)
    assert res["is_valid"] is False
    assert res["issues"]


def test_quality_consistency_between_sources() -> None:
    a = _bars("D", n=20)
    b = a.copy()
    b["close"] += 0.001
    res = DataQualityChecker.check_consistency(a, b, tolerance=1e-2)
    assert bool(res["is_consistent"]) is True

    c = a.copy()
    c["close"] *= 1.5
    res2 = DataQualityChecker.check_consistency(a, c, tolerance=1e-4)
    assert bool(res2["is_consistent"]) is False
    assert res2["mismatch_count"] > 0


def test_quality_detect_outliers_iqr() -> None:
    df = _bars("O", n=100)
    df.loc[df.index[50], "close"] = df["close"].median() * 10  # obvious outlier
    res = DataQualityChecker.detect_outliers(df, method="iqr")
    assert res["has_outliers"] is True
    assert res["total_outliers"] >= 1


def test_quality_report_dataframe() -> None:
    data = {"A": _bars("A"), "B": _bars("B")}
    report = DataQualityChecker.generate_quality_report(data)
    assert len(report) == 2
    assert set(report["symbol"]) == {"A", "B"}


# -- incremental updater -----------------------------------------------------

class _FakeProvider:
    """Returns synthetic bars for any symbol; counts calls."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def get_bars(self, symbols, start_date, end_date, frequency=DataFrequency.DAILY, adjust=None):
        self.calls += 1
        return {s: _bars(s, n=5, start="2024-06-03") for s in symbols}


def test_incremental_updater_runs(cache_dir: Path) -> None:
    cache = LocalCacheProvider(CacheConfig(root_path=cache_dir))
    cache.connect()
    provider = _FakeProvider()
    updater = IncrementalUpdater({"fake": provider}, cache)

    tasks = updater.schedule_update(["AAA", "BBB"], "fake", lookback_days=10)
    assert len(tasks) == 2
    result: UpdateResult = updater.run_incremental_update(tasks)
    assert isinstance(result, UpdateResult)
    assert result.total_symbols == 2
    assert result.successful == 2
    assert provider.calls == 2
    # Bars should now be in the cache.
    out = cache.get_bars(["AAA"], "2024-01-01", "2024-12-31")
    assert "AAA" in out


def test_incremental_updater_status(cache_dir: Path) -> None:
    cache = LocalCacheProvider(CacheConfig(root_path=cache_dir))
    cache.connect()
    updater = IncrementalUpdater({"fake": _FakeProvider()}, cache)
    updater.schedule_update(["AAA"], "fake")
    status = updater.get_update_status()
    assert status["total_tasks"] == 1
    assert status["pending"] == 1


def test_incremental_updater_unknown_provider_raises(cache_dir: Path) -> None:
    cache = LocalCacheProvider(CacheConfig(root_path=cache_dir))
    cache.connect()
    updater = IncrementalUpdater({}, cache)
    with pytest.raises(ValueError):
        updater.schedule_update(["AAA"], "nope")
