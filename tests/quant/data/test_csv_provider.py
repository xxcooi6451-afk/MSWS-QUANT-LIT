"""CSV snapshot provider 的测试（此前 28.9% 覆盖）。

覆盖单标的与多标的两种快照形态、按标的过滤、日期范围过滤与空目录降级。
"""
from __future__ import annotations

import hashlib
import json

import pytest

from quant.data.providers.csv import CsvProvider

_SINGLE_CSV = (
    "date,open,close,high,low,volume\n"
    "2024-01-02,10.0,10.5,10.8,9.9,1000\n"
    "2024-01-03,10.5,11.0,11.2,10.4,1200\n"
)

_MULTI_CSV = (
    "date,open,close,high,low,volume,code\n"
    "2024-01-02,10.0,10.5,10.8,9.9,1000,BK1229\n"
    "2024-01-02,20.0,20.5,20.8,19.9,2000,BK0546\n"
    "2024-01-03,10.5,11.0,11.2,10.4,1200,BK1229\n"
    "2024-01-03,20.5,21.0,21.2,20.4,2200,BK0546\n"
)


def _write_snapshot(root, snap_id, csv_text, created_at):
    snap_dir = root / snap_id
    (snap_dir / "market").mkdir(parents=True)
    payload = csv_text.encode("utf-8")
    (snap_dir / "market" / "daily.csv").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {
        "snapshot_id": snap_id,
        "dataset_name": "test",
        "dataset_version": "v1",
        "source": "test",
        "created_at": created_at,
        "effective_start": "2024-01-01",
        "effective_end": "2024-12-31",
        "timezone": "Asia/Shanghai",
        "checksum": digest,
        "record_count": 2,
        "granularity": "1d",
        "files": [{"path": "market\\daily.csv", "size": len(payload),
                   "sha256": digest}],
    }
    (snap_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    return snap_dir


@pytest.fixture()
def single_root(tmp_path):
    _write_snapshot(tmp_path, "SNAP-single", _SINGLE_CSV,
                    "2026-01-01T00:00:00+08:00")
    return tmp_path


@pytest.fixture()
def multi_root(tmp_path):
    _write_snapshot(tmp_path, "SNAP-multi", _MULTI_CSV,
                    "2026-01-01T00:00:00+08:00")
    return tmp_path


class TestSingleSymbolSnapshot:
    def test_returns_all_bars(self, single_root):
        result = CsvProvider(snapshot_root=single_root).fetch(
            "600519", "2024-01-01", "2024-12-31")
        assert result.request.records == 2
        assert [b["close"] for b in result.bars] == [10.5, 11.0]

    def test_date_range_filter(self, single_root):
        result = CsvProvider(snapshot_root=single_root).fetch(
            "600519", "2024-01-03", "2024-12-31")
        assert [b["date"] for b in result.bars] == ["2024-01-03"]

    def test_empty_range(self, single_root):
        result = CsvProvider(snapshot_root=single_root).fetch(
            "600519", "2025-01-01", "2025-12-31")
        assert result.bars == []
        assert result.request.records == 0


class TestMultiSymbolSnapshot:
    def test_filters_by_requested_symbol(self, multi_root):
        # 回归：原实现完全忽略 code，多标的快照会把所有标的的 bar 混在一起
        result = CsvProvider(snapshot_root=multi_root).fetch(
            "BK1229", "2024-01-01", "2024-12-31")
        assert [b["code"] for b in result.bars] == ["BK1229", "BK1229"]
        assert [b["close"] for b in result.bars] == [10.5, 11.0]

    def test_other_symbol_gets_its_own_bars(self, multi_root):
        result = CsvProvider(snapshot_root=multi_root).fetch(
            "BK0546", "2024-01-01", "2024-12-31")
        assert [b["close"] for b in result.bars] == [20.5, 21.0]

    def test_unknown_symbol_returns_empty(self, multi_root):
        result = CsvProvider(snapshot_root=multi_root).fetch(
            "BK9999", "2024-01-01", "2024-12-31")
        assert result.bars == []

    def test_matching_is_case_insensitive(self, multi_root):
        result = CsvProvider(snapshot_root=multi_root).fetch(
            "bk1229", "2024-01-01", "2024-12-31")
        assert len(result.bars) == 2


class TestDegradedPaths:
    def test_no_snapshot_root_returns_empty(self):
        result = CsvProvider().fetch("600519", "2024-01-01", "2024-12-31")
        assert result.bars == []

    def test_empty_root_returns_empty(self, tmp_path):
        result = CsvProvider(snapshot_root=tmp_path).fetch(
            "600519", "2024-01-01", "2024-12-31")
        assert result.bars == []

    def test_picks_the_newest_snapshot(self, tmp_path):
        _write_snapshot(tmp_path, "SNAP-old", _SINGLE_CSV,
                        "2026-01-01T00:00:00+08:00")
        newer = (
            "date,open,close,high,low,volume\n"
            "2024-01-02,30.0,30.5,30.8,29.9,3000\n"
        )
        _write_snapshot(tmp_path, "SNAP-new", newer,
                        "2026-06-01T00:00:00+08:00")
        result = CsvProvider(snapshot_root=tmp_path).fetch(
            "600519", "2024-01-01", "2024-12-31")
        assert [b["close"] for b in result.bars] == [30.5]

    def test_invalid_period_raises(self, single_root):
        with pytest.raises(ValueError):
            CsvProvider(snapshot_root=single_root).fetch(
                "600519", "2024-01-01", "2024-12-31", period="bogus")
