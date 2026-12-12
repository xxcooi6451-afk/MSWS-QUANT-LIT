"""Snapshot market-data loading pipeline contracts."""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from quant.common.errors import SnapshotIntegrityError
from quant.data.snapshot import SnapshotLoader, SnapshotManager


def _create_snapshot(tmp_path: Path, csv_text: str, *,
                     granularity: str = "1d") -> tuple[Path, str]:
    source = tmp_path / "source"
    (source / "market").mkdir(parents=True)
    filename = "daily.csv" if granularity == "1d" else f"{granularity}.csv"
    (source / "market" / filename).write_text(csv_text, encoding="utf-8")

    snapshot_id = "SNAP-PIPELINE-001"
    SnapshotManager(root=tmp_path / "snapshots").create(
        snapshot_id=snapshot_id,
        source_dir=source,
        dataset_name="pipeline",
        granularity=granularity,
    )
    return tmp_path / "snapshots", snapshot_id


def test_load_market_data_is_a_thin_pipeline_orchestrator() -> None:
    source = inspect.getsource(SnapshotLoader.load_market_data)
    assert len(source.splitlines()) <= 12, (
        "load_market_data() must only resolve the CSV and call focused "
        "read/normalize/cast/validate steps"
    )
    for helper in (
        "_market_csv_path", "_read_raw_csv", "_normalize_columns",
        "_cast_types", "_validate_bars",
    ):
        assert callable(getattr(SnapshotLoader, helper)), (
            f"SnapshotLoader is missing pipeline step: {helper}"
        )


def test_malformed_daily_row_raises_snapshot_integrity_error(tmp_path: Path) -> None:
    root, snapshot_id = _create_snapshot(
        tmp_path,
        "date,close,high,low,volume\n"
        "2026-09-15,2.0,3.0,0.5,100\n",
    )

    with pytest.raises(SnapshotIntegrityError, match=r"line 2.*open"):
        SnapshotLoader(root=root).load_market_data(snapshot_id)
