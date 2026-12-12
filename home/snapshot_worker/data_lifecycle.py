"""Retention policy for generated sector data artifacts.

The main sector CSV is the long-term ledger and is never deleted here. Generated
downloads, daily snapshots, backups, and regenerable caches have explicit,
bounded lifecycles instead of accumulating indefinitely.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_DAILY_DOWNLOAD_RE = re.compile(
    r"^(?:industry|concept|concept_top|boards)_(?P<date>\d{8})\.json$"
)
_DAILY_ARCHIVE_RE = re.compile(r"^(?P<date>\d{8})\.json$")
_MAIN_BACKUP_RE = re.compile(
    r"^sector_history_all_(?:backup|bk_amt)_(?P<stamp>\d{8}_\d{6})\.csv$"
)


@dataclass(frozen=True)
class RetentionPolicy:
    """Bounded retention limits for generated sector artifacts."""

    download_keep_days: int = 14
    daily_archive_keep_days: int = 730
    backup_keep_count: int = 7
    cache_max_age_days: int = 30

    def __post_init__(self) -> None:
        for field in (
            "download_keep_days",
            "daily_archive_keep_days",
            "backup_keep_count",
            "cache_max_age_days",
        ):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be a positive integer")


@dataclass(frozen=True)
class RetentionReport:
    deleted: tuple[Path, ...]
    retained: dict[str, int]
    protected: dict[str, bool]


def _normalized_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now


def _keep_last_dates(paths: list[tuple[str, Path]], keep_days: int) -> list[Path]:
    unique_dates = sorted({date for date, _ in paths})
    keep_dates = set(unique_dates[-keep_days:])
    return [path for date, path in paths if date not in keep_dates]


def _expired_downloads(sectors: Path, keep_days: int) -> list[Path]:
    candidates: list[tuple[str, Path]] = []
    for path in sectors.iterdir():
        match = _DAILY_DOWNLOAD_RE.match(path.name)
        if path.is_file() and match:
            candidates.append((match.group("date"), path))
    return _keep_last_dates(candidates, keep_days)


def _expired_daily_archives(daily_dir: Path, keep_days: int) -> list[Path]:
    candidates: list[tuple[str, Path]] = []
    for path in daily_dir.iterdir():
        match = _DAILY_ARCHIVE_RE.match(path.name)
        if path.is_file() and match:
            candidates.append((match.group("date"), path))
    return _keep_last_dates(candidates, keep_days)


def _expired_backups(history: Path, keep_count: int) -> list[Path]:
    candidates: list[tuple[str, Path]] = []
    for path in history.iterdir():
        match = _MAIN_BACKUP_RE.match(path.name)
        if path.is_file() and match:
            candidates.append((match.group("stamp"), path))
    return [path for _, path in sorted(candidates)[:-keep_count]]


def _expired_cache_files(history: Path, max_age_days: int, now: datetime) -> list[Path]:
    cutoff = now.timestamp() - max_age_days * 24 * 60 * 60
    expired: list[Path] = []

    for path in history.iterdir():
        if not path.name.startswith("_cache_"):
            continue
        if path.is_file() and path.stat().st_mtime < cutoff:
            expired.append(path)
        elif path.is_dir():
            expired.extend(
                item
                for item in path.rglob("*")
                if item.is_file() and item.stat().st_mtime < cutoff
            )
    return expired


def plan_retention(
    sectors_dir: Path,
    *,
    policy: RetentionPolicy | None = None,
    now: datetime | None = None,
) -> RetentionReport:
    """Return files eligible for deletion without modifying the filesystem."""

    root = sectors_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"sectors directory does not exist: {root}")

    selected_policy = policy or RetentionPolicy()
    current_time = _normalized_now(now)
    history = root / "history"
    daily = history / "daily"

    downloads = _expired_downloads(root, selected_policy.download_keep_days)
    archives = _expired_daily_archives(
        daily, selected_policy.daily_archive_keep_days
    )
    backups = _expired_backups(history, selected_policy.backup_keep_count)
    caches = _expired_cache_files(
        history, selected_policy.cache_max_age_days, current_time
    )
    deleted = tuple(sorted({*downloads, *archives, *backups, *caches}))

    retained_cache = sum(
        1
        for path in history.rglob("*")
        if path.is_file() and path.name.startswith("_cache_")
        and path not in deleted
    )
    cache_paths = [
        path
        for path in history.rglob("*")
        if path.is_file()
        and any(part.startswith("_cache_") for part in path.parts)
    ]
    retained_cache = len(cache_paths) - len(caches)
    retained_downloads = sum(
        1
        for path in root.iterdir()
        if path.is_file() and _DAILY_DOWNLOAD_RE.match(path.name)
        and path not in deleted
    )

    return RetentionReport(
        deleted=deleted,
        retained={
            "daily_downloads": retained_downloads,
            "daily_archives": len(list(daily.glob("*.json"))) - len(archives),
            "main_backups": len(list(history.glob("sector_history_all_backup_*.csv")))
            - len(backups),
            "cache_files": retained_cache,
        },
        protected={
            "main_csv": (history / "sector_history_all.csv").is_file(),
            "corrected_csv": (history / "sector_history_all_corrected.csv").is_file(),
            "status": (root / "status.json").is_file(),
            "pending_ledger": (history / "_merge_daily_pending.json").is_file(),
        },
    )


def apply_retention(
    sectors_dir: Path,
    *,
    policy: RetentionPolicy | None = None,
    now: datetime | None = None,
) -> RetentionReport:
    """Delete only files selected by ``plan_retention``.

    Deletion is deliberately a separate function from planning so callers can
    inspect a dry-run report before applying it.
    """

    report = plan_retention(sectors_dir, policy=policy, now=now)
    for path in report.deleted:
        path.unlink(missing_ok=True)
    return report
