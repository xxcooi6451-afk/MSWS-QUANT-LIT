"""LocalCacheProvider 的测试（此前 62.1% 覆盖）。

覆盖写入/读取往返、增量合并、日期过滤、时区混合、契约门、统计与清理。
存储统一用 CSV（parquet=False），避免依赖 pyarrow 引擎。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

from quant.data.providers.local_cache import CacheConfig, LocalCacheProvider


def _frame(values, dates=("2024-01-02",), tz=None):
    index = pd.DatetimeIndex(list(dates), tz=tz)
    return pd.DataFrame(
        {"open": values, "high": values, "low": values, "close": values,
         "volume": [100.0] * len(values)},
        index=index,
    )


def _provider(tmp_path, **cfg):
    options = {"root_path": tmp_path, "parquet": False}
    options.update(cfg)
    provider = LocalCacheProvider(CacheConfig(**options))
    provider.connect()
    return provider


class TestRoundTrip:
    def test_write_then_read(self, tmp_path):
        provider = _provider(tmp_path)
        assert provider.write_bars({
            "sh600519": _frame([1.0, 2.0], ("2024-01-02", "2024-01-03"))}) == {
                "sh600519": True}
        out = provider.get_bars(["sh600519"], "2024-01-01", "2024-01-31")
        assert list(out) == ["sh600519"]
        assert list(out["sh600519"]["close"]) == [1.0, 2.0]

    def test_missing_symbol_returns_empty(self, tmp_path):
        assert _provider(tmp_path).get_bars(
            ["nope"], "2024-01-01", "2024-01-31") == {}

    def test_date_range_filter(self, tmp_path):
        provider = _provider(tmp_path)
        provider.write_bars({"x": _frame(
            [1.0, 2.0, 3.0], ("2024-01-02", "2024-01-03", "2024-01-04"))})
        out = provider.get_bars(["x"], "2024-01-03", "2024-01-03")
        assert list(out["x"]["close"]) == [2.0]

    def test_symbol_index_is_rebuilt_on_connect(self, tmp_path):
        _provider(tmp_path).write_bars({"x": _frame([1.0])})
        fresh = _provider(tmp_path)
        assert "x" in fresh._symbol_map


class TestIncrementalMerge:
    def test_repeated_dates_keep_the_newest(self, tmp_path):
        provider = _provider(tmp_path)
        provider.write_bars({"x": _frame([1.0, 2.0], ("2024-01-02", "2024-01-03"))})
        provider.write_bars({"x": _frame([9.0, 3.0], ("2024-01-03", "2024-01-04"))})
        out = provider.get_bars(["x"], "2024-01-01", "2024-01-31")
        assert list(out["x"]["close"]) == [1.0, 9.0, 3.0]

    def test_duplicate_dates_within_one_call_keep_the_last(self, tmp_path):
        provider = _provider(tmp_path)
        provider.write_bars({"x": _frame([1.0, 2.0], ("2024-01-02", "2024-01-02"))})
        out = provider.get_bars(["x"], "2024-01-01", "2024-01-31")
        assert list(out["x"]["close"]) == [2.0]


class TestTimezoneHandling:
    def test_mixed_timezone_symbols(self, tmp_path):
        # 回归：get_bars 曾在循环内改写 start/end，第一个 tz-aware 的标的会把
        # 它们污染成 aware，后续 naive 的标的比较时抛 TypeError 被静默跳过。
        provider = _provider(tmp_path)
        provider.write_bars({
            "AWARE": _frame([1.0], tz="Asia/Shanghai"),
            "NAIVE": _frame([2.0]),
        })
        out = provider.get_bars(["AWARE", "NAIVE"], "2024-01-01", "2024-12-31")
        assert set(out) == {"AWARE", "NAIVE"}

    def test_naive_first_then_aware(self, tmp_path):
        provider = _provider(tmp_path)
        provider.write_bars({
            "NAIVE": _frame([2.0]),
            "AWARE": _frame([1.0], tz="Asia/Shanghai"),
        })
        out = provider.get_bars(["NAIVE", "AWARE"], "2024-01-01", "2024-12-31")
        assert set(out) == {"NAIVE", "AWARE"}


class TestContractGate:
    def test_violation_blocks_the_write(self, tmp_path):
        provider = _provider(tmp_path, enforce_contract=True)
        # 缺少 volume 等必需列
        bad = pd.DataFrame({"open": [1.0]}, index=pd.DatetimeIndex(["2024-01-02"]))
        assert provider.write_bars({"x": bad}) == {"x": False}
        assert "x" in provider.contract_violations

    def test_gate_off_by_default_lets_it_through(self, tmp_path):
        provider = _provider(tmp_path)
        bad = pd.DataFrame({"open": [1.0]}, index=pd.DatetimeIndex(["2024-01-02"]))
        assert provider.write_bars({"x": bad}) == {"x": True}


class TestStatsAndCleanup:
    def test_stats_counts_symbols(self, tmp_path):
        provider = _provider(tmp_path)
        provider.write_bars({"x": _frame([1.0]), "y": _frame([2.0])})
        stats = provider.get_cache_stats()
        assert stats["total_symbols"] == 2
        assert stats["root_path"] == str(tmp_path)

    def test_cleanup_removes_stale_files(self, tmp_path):
        provider = _provider(tmp_path)
        provider.write_bars({"x": _frame([1.0])})
        path = Path(provider._symbol_map["x"])
        old = time.time() - 400 * 86400
        os.utime(path, (old, old))
        assert provider.cleanup_old_data(max_age_days=30) == 1
        assert "x" not in provider._symbol_map

    def test_cleanup_keeps_fresh_files(self, tmp_path):
        provider = _provider(tmp_path)
        provider.write_bars({"x": _frame([1.0])})
        assert provider.cleanup_old_data(max_age_days=30) == 0
        assert "x" in provider._symbol_map
