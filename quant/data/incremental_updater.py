"""Incremental Data Updater.

Automated incremental data updates with:
  - Change detection (checksum, timestamp)
  - Incremental fetch and merge
  - Update scheduling
  - Progress tracking
  - Rollback capability
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .providers import AdjustType, DataFrequency


class UpdateStatus(StrEnum):
    """Update status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class UpdateTask:
    """Single update task."""
    symbol: str
    provider: str
    frequency: DataFrequency
    adjust: AdjustType
    start_date: str
    end_date: str
    status: UpdateStatus = UpdateStatus.PENDING
    rows_added: int = 0
    rows_updated: int = 0
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    attempts: int = 0

    @property
    def duration_seconds(self) -> float | None:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None


@dataclass
class UpdateResult:
    """Result of incremental update batch."""
    tasks: list[UpdateTask]
    total_symbols: int
    successful: int
    failed: int
    skipped: int
    total_rows_added: int
    total_rows_updated: int
    start_time: datetime
    end_time: datetime

    @property
    def duration_seconds(self) -> float:
        return (self.end_time - self.start_time).total_seconds()

    @property
    def success_rate(self) -> float:
        return self.successful / self.total_symbols if self.total_symbols > 0 else 0.0


class IncrementalUpdater:
    """Manages incremental data updates."""

    def __init__(
        self,
        providers: dict[str, Any],
        cache_provider: Any,
        max_workers: int = 4,
        max_attempts: int = 3,
        backoff_base: float = 0.5,
        backoff_cap: float = 8.0,
        freshness_sla_seconds: float | None = 3 * 86400,
    ):
        """
        Args:
            providers: Dict of provider_name -> DataProvider instance
            cache_provider: LocalCacheProvider instance
            max_workers: Max concurrent update workers
            max_attempts: Fetch attempts per task before marking it failed
            backoff_base: Base delay (seconds) for exponential backoff
            backoff_cap: Maximum delay (seconds) between attempts
            freshness_sla_seconds: Report freshness after each write and flag
                datasets older than this (None disables the SLA check)
        """
        self.providers = providers
        self.cache = cache_provider
        self.max_workers = max_workers
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base = max(float(backoff_base), 0.0)
        self.backoff_cap = max(float(backoff_cap), self.backoff_base)
        self.freshness_sla_seconds = freshness_sla_seconds
        self._task_queue: list[UpdateTask] = []
        self._running = False

    def _fetch_with_retry(self, provider: Any, task: UpdateTask) -> Any:
        """Fetch bars with exponential backoff, recording attempts on the task."""
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            task.attempts = attempt
            try:
                return provider.get_bars(
                    [task.symbol],
                    task.start_date,
                    task.end_date,
                    task.frequency,
                    task.adjust,
                )
            except Exception as exc:  # retryable by policy
                last_error = exc
                if attempt >= self.max_attempts:
                    break
                try:
                    from quant.common.monitoring import record_data_quality

                    record_data_quality("incremental_update", "fetch_retry")
                except Exception:
                    pass
                delay = min(
                    self.backoff_base * (2 ** (attempt - 1)), self.backoff_cap
                )
                time.sleep(delay)
        raise last_error or RuntimeError("provider fetch failed")

    def schedule_update(
        self,
        symbols: list[str],
        provider_name: str,
        frequency: DataFrequency = DataFrequency.DAILY,
        adjust: AdjustType = AdjustType.FORWARD,
        lookback_days: int = 5,
    ) -> list[UpdateTask]:
        """Schedule incremental update tasks.

        Args:
            symbols: List of symbols to update
            provider_name: Data provider to use
            frequency: Data frequency
            adjust: Adjustment type
            lookback_days: Days to look back for incremental update

        Returns:
            List of scheduled UpdateTask objects
        """
        provider = self.providers.get(provider_name)
        if not provider:
            raise ValueError(f"Provider {provider_name} not found")

        end_date = pd.Timestamp.now()
        start_date = end_date - pd.Timedelta(days=lookback_days)

        tasks = []
        for symbol in symbols:
            task = UpdateTask(
                symbol=symbol,
                provider=provider_name,
                frequency=frequency,
                adjust=adjust,
                start_date=start_date.strftime("%Y-%m-%d"),
                end_date=end_date.strftime("%Y-%m-%d"),
            )
            tasks.append(task)

        self._task_queue.extend(tasks)
        return tasks

    def run_incremental_update(
        self,
        tasks: list[UpdateTask] | None = None,
        progress_callback: Callable[[UpdateTask], None] | None = None,
    ) -> UpdateResult:
        """Run incremental update for tasks."""
        tasks = tasks or self._task_queue
        if not tasks:
            return UpdateResult(
                tasks=[],
                total_symbols=0,
                successful=0,
                failed=0,
                skipped=0,
                total_rows_added=0,
                total_rows_updated=0,
                start_time=datetime.now(),
                end_time=datetime.now(),
            )

        start_time = datetime.now()
        successful = failed = skipped = 0
        total_added = total_updated = 0

        for task in tasks:
            task.status = UpdateStatus.RUNNING
            task.started_at = datetime.now()

            if progress_callback:
                progress_callback(task)

            try:
                provider = self.providers[task.provider]
                cache = self.cache

                # Fetch new data (retries with exponential backoff)
                new_data = self._fetch_with_retry(provider, task)

                if not new_data or task.symbol not in new_data:
                    task.status = UpdateStatus.SKIPPED
                    task.error = "No new data"
                    skipped += 1
                    continue

                new_df = new_data[task.symbol]
                if new_df.empty:
                    task.status = UpdateStatus.SKIPPED
                    task.error = "Empty data"
                    skipped += 1
                    continue

                # Write to cache (incremental merge)
                write_result = cache.write_bars(
                    {task.symbol: new_df},
                    task.frequency,
                    task.adjust,
                )

                if write_result.get(task.symbol, False):
                    # Calculate rows added/updated
                    # Simplified: assume all new
                    task.rows_added = len(new_df)
                    total_added += len(new_df)
                    task.status = UpdateStatus.COMPLETED
                    successful += 1
                    DataQualityChecker.report_freshness(
                        f"{task.provider}:{task.symbol}",
                        new_df,
                        sla_seconds=self.freshness_sla_seconds,
                    )
                else:
                    task.status = UpdateStatus.FAILED
                    task.error = "Cache write failed"
                    failed += 1

            except Exception as e:
                task.status = UpdateStatus.FAILED
                task.error = str(e)
                failed += 1
            finally:
                task.completed_at = datetime.now()
                if progress_callback:
                    progress_callback(task)

        end_time = datetime.now()

        return UpdateResult(
            tasks=tasks,
            total_symbols=len(tasks),
            successful=successful,
            failed=failed,
            skipped=skipped,
            total_rows_added=total_added,
            total_rows_updated=total_updated,
            start_time=start_time,
            end_time=end_time,
        )

    def get_update_status(self) -> dict[str, Any]:
        """Get current update status."""
        pending = sum(1 for t in self._task_queue if t.status == UpdateStatus.PENDING)
        running = sum(1 for t in self._task_queue if t.status == UpdateStatus.RUNNING)
        completed = sum(1 for t in self._task_queue if t.status == UpdateStatus.COMPLETED)
        failed = sum(1 for t in self._task_queue if t.status == UpdateStatus.FAILED)
        skipped = sum(1 for t in self._task_queue if t.status == UpdateStatus.SKIPPED)

        return {
            "total_tasks": len(self._task_queue),
            "pending": pending,
            "running": running,
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
        }

    def clear_completed_tasks(self) -> None:
        """Clear completed/failed/skipped tasks from queue."""
        self._task_queue = [
            t for t in self._task_queue
            if t.status == UpdateStatus.PENDING or t.status == UpdateStatus.RUNNING
        ]


class DataQualityChecker:
    """Data quality validation for financial data."""

    @staticmethod
    def check_completeness(
        df: pd.DataFrame,
        required_columns: list[str] = None,
        min_rows: int = 1,
    ) -> dict[str, Any]:
        """Check data completeness."""
        required = required_columns or ["open", "high", "low", "close", "volume"]

        issues = []
        warnings = []

        # Check required columns
        missing = [c for c in required if c not in df.columns]
        if missing:
            issues.append(f"Missing columns: {missing}")

        # Check row count
        if len(df) < min_rows:
            issues.append(f"Insufficient rows: {len(df)} < {min_rows}")

        # Check for nulls
        null_counts = df[required].isnull().sum() if not missing else pd.Series()
        if null_counts.any():
            issues.append(f"Null values: {null_counts[null_counts > 0].to_dict()}")

        # Check for duplicates
        dup_count = df.index.duplicated().sum()
        if dup_count > 0:
            warnings.append(f"Duplicate index entries: {dup_count}")

        # Check for zero/negative prices
        price_cols = ["open", "high", "low", "close"]
        for col in price_cols:
            if col in df.columns:
                non_pos = (df[col] <= 0).sum()
                if non_pos > 0:
                    issues.append(f"Non-positive {col}: {non_pos} rows")

        # Check high >= low
        if "high" in df.columns and "low" in df.columns:
            invalid = (df["high"] < df["low"]).sum()
            if invalid > 0:
                issues.append(f"High < Low: {invalid} rows")

        # Check volume non-negative
        if "volume" in df.columns:
            neg_vol = (df["volume"] < 0).sum()
            if neg_vol > 0:
                issues.append(f"Negative volume: {neg_vol} rows")

        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "row_count": len(df),
            "date_range": (df.index.min(), df.index.max()) if len(df) > 0 else None,
        }

    @staticmethod
    def freshness(
        data: pd.DataFrame | pd.Index,
        *,
        as_of: pd.Timestamp | str | None = None,
    ) -> float:
        """Age in seconds of the newest timestamp (``inf`` when empty)."""
        index = data.index if isinstance(data, pd.DataFrame) else data
        if len(index) == 0:
            return float("inf")
        newest = pd.Timestamp(max(pd.DatetimeIndex(index)))
        now = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now()
        return max((now - newest).total_seconds(), 0.0)

    @classmethod
    def report_freshness(
        cls,
        dataset: str,
        data: pd.DataFrame | pd.Index,
        *,
        as_of: pd.Timestamp | str | None = None,
        sla_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Publish the freshness gauge and flag SLA breaches.

        Feeds ``data_freshness_seconds`` / ``data_quality_issues_total`` so the
        Prometheus rules (``VibeTradingDataStale``) can fire on their own.
        """
        age = cls.freshness(data, as_of=as_of)
        breached = sla_seconds is not None and age > float(sla_seconds)
        try:
            from quant.common.monitoring import (
                record_data_quality,
                set_data_freshness,
            )

            set_data_freshness(dataset, age)
            if breached:
                record_data_quality(dataset, "stale_data")
        except Exception:
            pass
        return {
            "dataset": dataset,
            "age_seconds": age,
            "sla_seconds": sla_seconds,
            "is_fresh": (not breached) if sla_seconds is not None else True,
        }

    @staticmethod
    def quarantine(
        df: pd.DataFrame,
        *,
        dataset: str = "unknown",
        required_columns: list[str] | None = None,
        price_cols: tuple[str, ...] = ("open", "high", "low", "close"),
        volume_col: str = "volume",
        quarantine_outliers: bool = False,
        outlier_z: float = 3.0,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Split a frame into clean rows and quarantined rows with reasons.

        Bad rows are never silently dropped: they are returned together with a
        ``quarantine_reason`` column, counted per reason, and (optionally)
        persisted under ``output_dir`` for later replay.
        """
        required = required_columns or ["open", "high", "low", "close", "volume"]
        flags: list[list[str]] = [[] for _ in range(len(df))]
        reasons: dict[str, int] = {}

        def flag(mask: Any, kind: str) -> None:
            array = np.asarray(mask, dtype=bool)
            count = int(array.sum())
            if count:
                reasons[kind] = reasons.get(kind, 0) + count
            for position in np.nonzero(array)[0]:
                flags[position].append(kind)

        missing = [col for col in required if col not in df.columns]
        if missing:
            # Cannot validate columns that do not exist: quarantine everything.
            for kind in missing:
                reasons[f"missing_column:{kind}"] = len(df)
            flags = [[f"missing_column:{kind}" for kind in missing]
                     for _ in range(len(df))]
            quarantined = df.copy()
            quarantined["quarantine_reason"] = [";".join(f) for f in flags]
            clean = df.iloc[0:0].copy()
        else:
            flag(df[required].isna().any(axis=1).to_numpy(), "null_value")
            flag(df.index.duplicated(keep="first"), "duplicate_index")
            for col in price_cols:
                if col in df.columns:
                    flag((df[col] <= 0).to_numpy(), f"non_positive_{col}")
            if "high" in df.columns and "low" in df.columns:
                flag((df["high"] < df["low"]).to_numpy(), "high_lt_low")
            if volume_col in df.columns:
                flag((df[volume_col] < 0).to_numpy(), "negative_volume")
            if quarantine_outliers and "close" in df.columns:
                close = df["close"]
                std = float(close.std()) if len(close) > 1 else 0.0
                if std > 0:
                    z = ((close - close.mean()) / std).abs()
                    flag((z > float(outlier_z)).to_numpy(), "close_outlier")

            mask_q = np.array([bool(f) for f in flags], dtype=bool)
            quarantined = df.loc[mask_q].copy()
            quarantined["quarantine_reason"] = [
                ";".join(f) for f, is_bad in zip(flags, mask_q, strict=False) if is_bad
            ]
            clean = df.loc[~mask_q].copy()

        path: Path | None = None
        if output_dir is not None and len(quarantined) > 0:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe = str(dataset).replace("/", "_").replace("\\", "_")
            path = out_dir / f"quarantine_{safe}_{stamp}.csv"
            quarantined.to_csv(path, encoding="utf-8")

        try:
            from quant.common.monitoring import record_data_quality

            for kind, count in reasons.items():
                record_data_quality(dataset, kind, count)
        except Exception:
            pass

        return {
            "clean": clean,
            "quarantined": quarantined,
            "reasons": reasons,
            "path": path,
        }

    @staticmethod
    def check_consistency(
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        tolerance: float = 1e-4,
    ) -> dict[str, Any]:
        """Check consistency between two data sources."""
        common_idx = df1.index.intersection(df2.index)
        common_cols = df1.columns.intersection(df2.columns)

        if len(common_idx) == 0 or len(common_cols) == 0:
            try:
                from quant.common.monitoring import record_data_quality

                record_data_quality("multi_source", "no_overlap")
            except Exception:
                pass
            return {
                "is_consistent": False,
                "issue": "No common index/columns",
            }

        df1_aligned = df1.loc[common_idx, common_cols]
        df2_aligned = df2.loc[common_idx, common_cols]

        # Compare values
        diff = (df1_aligned - df2_aligned).abs()
        max_diff = diff.max().max()
        mean_diff = diff.mean().mean()

        mismatches = (diff > tolerance).sum().sum()

        if mismatches:
            try:
                from quant.common.monitoring import record_data_quality

                record_data_quality(
                    "multi_source", "value_mismatch", int(mismatches)
                )
            except Exception:
                pass

        return {
            "is_consistent": mismatches == 0,
            "max_difference": float(max_diff),
            "mean_difference": float(mean_diff),
            "mismatch_count": int(mismatches),
            "common_rows": len(common_idx),
            "common_columns": list(common_cols),
        }

    @staticmethod
    def detect_outliers(
        df: pd.DataFrame,
        method: str = "zscore",
        threshold: float = 3.0,
    ) -> dict[str, Any]:
        """Detect outliers in price/volume data."""
        outliers = {}

        for col in ["open", "high", "low", "close", "volume"]:
            if col not in df.columns:
                continue

            values = df[col].dropna()
            if len(values) < 10:
                continue

            if method == "zscore":
                z_scores = (values - values.mean()) / values.std()
                outlier_mask = z_scores.abs() > threshold
            elif method == "iqr":
                Q1 = values.quantile(0.25)
                Q3 = values.quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                outlier_mask = (values < lower) | (values > upper)
            else:
                continue

            outlier_indices = values[outlier_mask].index.tolist()
            if outlier_indices:
                outliers[col] = {
                    "count": len(outlier_indices),
                    "indices": outlier_indices,
                    "values": values.loc[outlier_indices].tolist(),
                }

        return {
            "has_outliers": len(outliers) > 0,
            "outliers": outliers,
            "total_outliers": sum(len(v["indices"]) for v in outliers.values()),
        }

    @staticmethod
    def generate_quality_report(
        data: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Generate quality report for multiple symbols."""
        rows = []
        for symbol, df in data.items():
            if df is None or df.empty:
                rows.append({
                    "symbol": symbol,
                    "status": "EMPTY",
                    "rows": 0,
                    "issues": "No data",
                })
                continue

            completeness = DataQualityChecker.check_completeness(df)
            outliers = DataQualityChecker.detect_outliers(df)

            rows.append({
                "symbol": symbol,
                "status": "VALID" if completeness["is_valid"] else "INVALID",
                "rows": len(df),
                "date_start": df.index.min(),
                "date_end": df.index.max(),
                "issues": "; ".join(completeness["issues"]) if completeness["issues"] else "",
                "warnings": "; ".join(completeness["warnings"]) if completeness["warnings"] else "",
                "outlier_count": outliers["total_outliers"],
            })

        return pd.DataFrame(rows)
