from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from home.snapshot_worker.data_lifecycle import (
    RetentionPolicy,
    apply_retention,
    plan_retention,
)

ROOT = Path(__file__).resolve().parents[2]


def _touch(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _set_mtime(path: Path, timestamp: datetime) -> None:
    seconds = timestamp.timestamp()
    os.utime(path, (seconds, seconds))


def _make_tree(tmp_path: Path) -> Path:
    sectors = tmp_path / "sectors"
    history = sectors / "history"
    daily = history / "daily"
    kline_cache = history / "_cache_kline"

    for name in (
        "sector_history_all.csv",
        "sector_history_all_corrected.csv",
        "_merge_daily_pending.json",
    ):
        _touch(history / name)

    _touch(sectors / "status.json")
    _touch(sectors / "unrelated.txt")

    for day in range(1, 11):
        stamp = f"202001{day:02d}"
        _touch(sectors / f"industry_{stamp}.json")
        _touch(sectors / f"concept_{stamp}.json")
        _touch(sectors / f"concept_top_{stamp}.json")
        _touch(sectors / f"boards_{stamp}.json")
        _touch(daily / f"{stamp}.json")
        _touch(
            history
            / f"sector_history_all_backup_202001{day:02d}_000000.csv"
        )

    now = datetime(2030, 1, 1, tzinfo=UTC)
    old = now - timedelta(days=31)
    fresh = now - timedelta(days=1)
    _set_mtime(_touch(history / "_cache_industry_flow.json"), old)
    _set_mtime(_touch(history / "_cache_ths_catalog.json"), fresh)
    _set_mtime(_touch(kline_cache / "BK_OLD.json"), old)
    _set_mtime(_touch(kline_cache / "BK_NEW.json"), fresh)

    return sectors


def test_lifecycle_policy_and_plan(tmp_path: Path) -> None:
    sectors = _make_tree(tmp_path)
    policy = RetentionPolicy(
        download_keep_days=5,
        daily_archive_keep_days=7,
        backup_keep_count=3,
        cache_max_age_days=30,
    )
    now = datetime(2030, 1, 1, tzinfo=UTC)

    report = plan_retention(sectors, policy=policy, now=now)

    deleted = set(report.deleted)
    assert not any(
        path in deleted
        for path in (
            sectors / "history" / "sector_history_all.csv",
            sectors / "history" / "sector_history_all_corrected.csv",
            sectors / "status.json",
            sectors / "history" / "_merge_daily_pending.json",
            sectors / "unrelated.txt",
        )
    )

    for day in range(1, 6):
        stamp = f"202001{day:02d}"
        assert sectors / f"industry_{stamp}.json" in deleted
        assert sectors / f"concept_{stamp}.json" in deleted
        assert sectors / f"concept_top_{stamp}.json" in deleted
        assert sectors / f"boards_{stamp}.json" in deleted
    for day in range(1, 4):
        assert sectors / "history" / "daily" / f"202001{day:02d}.json" in deleted
    for day in range(1, 8):
        backup = (
            sectors
            / "history"
            / f"sector_history_all_backup_202001{day:02d}_000000.csv"
        )
        assert backup in deleted

    assert sectors / "history" / "_cache_industry_flow.json" in deleted
    assert sectors / "history" / "_cache_kline" / "BK_OLD.json" in deleted
    assert sectors / "history" / "_cache_ths_catalog.json" not in deleted
    assert sectors / "history" / "_cache_kline" / "BK_NEW.json" not in deleted

    assert len(deleted) == 20 + 3 + 7 + 2
    assert report.retained["daily_archives"] == 7
    assert report.retained["main_backups"] == 3
    assert report.retained["cache_files"] == 2
    assert report.protected["main_csv"] is True


def test_apply_retention_is_explicit_and_deletes_only_selected_files(
    tmp_path: Path,
) -> None:
    sectors = _make_tree(tmp_path)
    policy = RetentionPolicy(
        download_keep_days=5,
        daily_archive_keep_days=7,
        backup_keep_count=3,
        cache_max_age_days=30,
    )
    now = datetime(2030, 1, 1, tzinfo=UTC)

    planned = plan_retention(sectors, policy=policy, now=now)
    assert all(path.exists() for path in planned.deleted)

    result = apply_retention(sectors, policy=policy, now=now)

    assert set(result.deleted) == set(planned.deleted)
    assert all(not path.exists() for path in result.deleted)
    assert (sectors / "history" / "sector_history_all.csv").exists()
    assert (sectors / "history" / "sector_history_all_corrected.csv").exists()
    assert (sectors / "status.json").exists()
    assert (sectors / "unrelated.txt").exists()
    assert (sectors / "history" / "_merge_daily_pending.json").exists()
    assert (sectors / "history" / "daily" / "20200104.json").exists()
    assert (
        sectors
        / "history"
        / "sector_history_all_backup_20200108_000000.csv"
    ).exists()
    assert (sectors / "history" / "_cache_kline" / "BK_NEW.json").exists()


def test_invalid_policy_is_rejected() -> None:
    try:
        RetentionPolicy(
            download_keep_days=0,
            daily_archive_keep_days=7,
            backup_keep_count=3,
            cache_max_age_days=30,
        )
    except ValueError as exc:
        assert "download_keep_days" in str(exc)
    else:
        raise AssertionError("expected invalid retention policy to fail")


def test_scheduler_applies_lifecycle_after_merge() -> None:
    scheduler = (
        ROOT
        / "home"
        / "snapshot_worker"
        / "daily_scheduler.py"
    ).read_text(encoding="utf-8")
    module = (
        ROOT
        / "home"
        / "snapshot_worker"
        / "data_lifecycle.py"
    ).read_text(encoding="utf-8")

    assert "step2c_apply_data_lifecycle" in scheduler
    assert "step2c_apply_data_lifecycle()" in scheduler
    assert "apply_retention" in module
    assert "  - Step 2c:" in scheduler
