"""Offline behavior contracts for snapshot source preparation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from home.snapshot_worker import data_preparer


def _write_snapshot(sectors: Path, trade_date: str, items: list[dict]) -> Path:
    date_stamp = trade_date.replace("-", "")
    daily_dir = sectors / "history" / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    path = daily_dir / f"{date_stamp}.json"
    path.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return path


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def test_prepare_source_dir_writes_expected_market_and_security_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sectors = tmp_path / "sectors"
    _write_snapshot(
        sectors,
        "2026-01-02",
        [
            {
                "code": "881001",
                "name": "测试行业",
                "type": "行业",
                "pct": 2.5,
                "amount": 123.4,
                "net_inflow": 11.2,
                "super_inflow": 1.1,
                "big_inflow": 2.2,
                "mid_inflow": 3.3,
                "small_inflow": 4.4,
            },
            {
                "code": "885001",
                "name": "测试概念",
                "type": "概念",
            },
        ],
    )
    monkeypatch.setattr(data_preparer, "SECTORS_DIR", sectors)
    work_dir = tmp_path / "work"

    source = data_preparer.prepare_source_dir("2026-01-02", work_dir)

    daily_header, daily_rows = _read_csv(source / "market" / "daily.csv")
    assert daily_header == [
        "date", "open", "close", "high", "low", "volume",
        "code", "name", "type", "pct", "amount", "net_inflow",
        "super_inflow", "big_inflow", "mid_inflow", "small_inflow",
    ]
    assert daily_rows[0] == [
        "2026-01-02", "102.5", "102.5", "103.0125", "101.9875", "123.4",
        "881001", "测试行业", "行业", "2.5", "123.4", "11.2",
        "1.1", "2.2", "3.3", "4.4",
    ]
    assert daily_rows[1] == [
        "2026-01-02", "100.0", "100.0", "100.5", "99.5", "0.0",
        "885001", "测试概念", "概念", "0.0", "0.0", "0.0",
        "0.0", "0.0", "0.0", "0.0",
    ]
    assert data_preparer.count_records(source) == 2

    security_header, security_rows = _read_csv(source / "meta" / "security.csv")
    assert security_header == [
        "code", "name", "listing_date", "delisting_date", "exchange"
    ]
    assert security_rows == [
        ["881001", "测试行业", "2020-01-01", "", "SECTOR"],
        ["885001", "测试概念", "2020-01-01", "", "SECTOR"],
    ]


def test_prepare_source_dir_rejects_empty_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sectors = tmp_path / "sectors"
    _write_snapshot(sectors, "2026-01-02", [])
    monkeypatch.setattr(data_preparer, "SECTORS_DIR", sectors)

    with pytest.raises(ValueError, match="items=\\[\\]"):
        data_preparer.prepare_source_dir("2026-01-02", tmp_path / "work")
