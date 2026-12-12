"""Factor Maintenance Scheduler

Periodic revalidation of stored factors. The scheduler is usable in three ways:

1. Pull-based  : call ``run_cycle(factor_data, forward_returns)`` from any
                 external scheduler (cron / APScheduler / Celery beat).
2. In-process  : ``start_background(...)`` runs a daemon thread that calls
                 ``run_cycle`` every ``interval_seconds``.
3. One-shot    : ``run_revalidation_job(...)`` is a pure function entry point.

Revalidation recomputes IC / ICIR / stability / decay from fresh data and
transitions the factor's status:

    ICIR 显著下滑   -> DECAYED
    ICIR <= 0       -> FAILED
    其余按阈值     -> STRONG / VALID / WEAK
"""
from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from quant.factors.lifecycle import FactorLifecycleManager

from .lisp_eval import evaluate_lisp_expression
from .models import (
    FactorLifecycleState,
    FactorMetrics,
    FactorRecord,
    FactorStatus,
)
from .storage import FactorStorage

logger = logging.getLogger(__name__)


@dataclass
class RevalidationConfig:
    """Configuration for periodic factor revalidation."""
    interval_days: int = 30
    decay_icir_drop: float = 0.5   # >50% drop in ICIR -> DECAYED
    fail_icir: float = 0.0         # ICIR <= this -> FAILED
    max_batch: int = 200
    min_samples: int = 30
    auto_archive_failed: bool = False
    forward_days: int = 1


@dataclass
class RevalidationReport:
    """Summary of one revalidation cycle."""
    checked: int = 0
    revalidated: int = 0
    decayed: int = 0
    failed: int = 0
    improved: int = 0
    unchanged: int = 0
    skipped: int = 0
    degraded: int = 0
    errors: list[str] = field(default_factory=list)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    status: str = "completed"
    data_fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "checked": self.checked,
            "revalidated": self.revalidated,
            "decayed": self.decayed,
            "failed": self.failed,
            "improved": self.improved,
            "unchanged": self.unchanged,
            "skipped": self.skipped,
            "degraded": self.degraded,
            "errors": self.errors,
            "status": self.status,
            "data_fingerprint": self.data_fingerprint,
        }
        if self.started_at:
            d["started_at"] = self.started_at.isoformat()
        if self.finished_at:
            d["finished_at"] = self.finished_at.isoformat()
        return d


class FactorMaintenanceScheduler:
    """Drives periodic revalidation of the factor library."""

    def __init__(
        self,
        storage: FactorStorage,
        config: RevalidationConfig | None = None,
        evaluator: Callable | None = None,
        lifecycle: FactorLifecycleManager | None = None,
    ):
        self.storage = storage
        self.config = config or RevalidationConfig()
        if lifecycle is None:
            from quant.factors.lifecycle import FactorLifecycleManager

            lifecycle = FactorLifecycleManager(storage)
        self.lifecycle = lifecycle
        self._evaluator = evaluator
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._provider: Callable[[], tuple] | None = None
        self.last_report: RevalidationReport | None = None
        self.last_run_at: datetime | None = None

    # --------------------------------------------------------------- planning
    def get_due_factors(self, days: int | None = None,
                        now: datetime | None = None) -> list[FactorRecord]:
        """Return factors whose last validation is older than the interval."""
        days = days if days is not None else self.config.interval_days
        now = now or datetime.now()
        cutoff = now - timedelta(days=days)
        factors = self.storage.list_factors(limit=10000)
        due = [
            f for f in factors
            if f.last_validated is None or f.last_validated < cutoff
        ]
        # Never revalidate explicitly archived factors
        due = [f for f in due if f.status != FactorStatus.ARCHIVED]
        return due[: self.config.max_batch]

    def next_due_time(self, now: datetime | None = None) -> datetime | None:
        """Earliest time a factor will next need revalidation."""
        now = now or datetime.now()
        factors = self.storage.list_factors(limit=10000)
        if not factors:
            return None
        times = []
        for f in factors:
            if f.status == FactorStatus.ARCHIVED:
                continue
            base = f.last_validated or f.created_at
            times.append(base + timedelta(days=self.config.interval_days))
        return min(times) if times else None

    def build_plan(self, now: datetime | None = None) -> dict[str, Any]:
        """Describe what the next cycle would do (dry-run)."""
        due = self.get_due_factors(now=now)
        return {
            "due_count": len(due),
            "due_factor_ids": [f.factor_id for f in due],
            "next_due_time": (self.next_due_time(now).isoformat()
                              if self.next_due_time(now) else None),
            "interval_days": self.config.interval_days,
        }

    # ----------------------------------------------------------- revalidation
    @staticmethod
    def _p_value_from_report(report) -> float:
        t = getattr(report, "t_stat", 0.0) or 0.0
        n = getattr(report, "n_periods", 0) or 0
        if n < 3 or t == 0.0:
            return 1.0
        try:
            from scipy import stats as _stats
            return float(2.0 * (1.0 - _stats.t.cdf(abs(t), df=n - 1)))
        except Exception:
            return 1.0

    def _compute_metrics(self, record: FactorRecord,
                         factor_data: dict[str, Any],
                         forward_returns: pd.Series) -> FactorMetrics | None:
        """Recompute metrics for a factor from fresh data."""
        from quant.factors.mining.ic_evaluator import evaluate_factor
        try:
            if self._is_panel_input(factor_data, forward_returns):
                return self._compute_panel_metrics(
                    record, factor_data, forward_returns
                )
            idx = self._resolve_index(factor_data, forward_returns)
            vals = evaluate_lisp_expression(
                record.formula.expression,
                {k: np.asarray(v, dtype=float)
                 for k, v in factor_data.items()})
            fs = pd.Series(np.asarray(vals, dtype=float), index=idx, name="f")
            ret = forward_returns.reindex(fs.index)
            pair = pd.DataFrame({"f": fs, "r": ret}).dropna()
            if len(pair) < self.config.min_samples:
                return None
            rep = evaluate_factor(pair["f"], pair["r"])
            # decay AUC via lag correlation
            ics = []
            for lag in range(min(20, len(pair) - 1) + 1):
                shifted = fs.shift(lag)
                sub = pd.DataFrame({"f": shifted, "r": ret}).dropna()
                if len(sub) < 10:
                    ics.append(0.0)
                    continue
                c = sub["f"].corr(sub["r"], method="spearman")
                ics.append(float(c) if pd.notna(c) else 0.0)
            decay_auc = 0.0
            if ics and ics[0] != 0:
                norm = np.clip(np.array(ics) / ics[0], 0, 1)
                decay_auc = float(np.trapezoid(norm) / len(norm))
            return FactorMetrics(
                ic_mean=rep.ic_mean or 0.0,
                ic_std=rep.ic_std or 0.0,
                icir=rep.icir or 0.0,
                t_stat=rep.t_stat or 0.0,
                p_value=self._p_value_from_report(rep),
                decay_auc=decay_auc,
                n_samples=len(pair),
            )
        except Exception as e:
            logger.debug("Recompute failed for %s: %s",
                         record.factor_id, e)
            return None

    @staticmethod
    def _is_panel_input(factor_data, forward_returns) -> bool:
        return (
            isinstance(factor_data, dict)
            and isinstance(factor_data.get("close"), pd.DataFrame)
            and isinstance(forward_returns, pd.DataFrame)
        )

    @staticmethod
    def _data_fingerprint(factor_data, forward_returns) -> str:
        from quant.common.reproducibility import frame_fingerprint, panel_fingerprint

        panel_hash = panel_fingerprint(factor_data)
        returns_hash = frame_fingerprint(forward_returns)
        return hashlib.sha256(
            (panel_hash + returns_hash).encode("ascii")
        ).hexdigest()

    def _compute_panel_metrics(
        self,
        record: FactorRecord,
        factor_data: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
    ) -> FactorMetrics | None:
        """Use the AutoMining expression adapter and cross-sectional Rank IC."""
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as fm

        from .auto_mining import AutoMiningPipeline

        close = factor_data["close"]
        index = close.index
        assets = close.columns.intersection(forward_returns.columns)
        forward = forward_returns.reindex(index=index, columns=assets)
        values = AutoMiningPipeline._evaluate_expression_panel(
            record.formula.expression, factor_data, index, assets
        )
        report = AutoMiningPipeline._panel_ic_report(
            values, forward, record.formula.expression
        )
        if report.n_periods < self.config.min_samples:
            return None

        factor_values = values.to_numpy(dtype=float)
        return_values = forward.to_numpy(dtype=float)
        valid_pairs = values.notna() & forward.notna()
        valid_dates = values.dropna(how="all").index
        return FactorMetrics(
            ic_mean=report.ic_mean or 0.0,
            ic_std=report.ic_std or 0.0,
            icir=report.icir or 0.0,
            t_stat=report.t_stat or 0.0,
            p_value=self._p_value_from_report(report),
            stability=fm.compute_stability(
                factor_values, return_values, min_periods=20
            ),
            decay_auc=fm.compute_decay(
                factor_values,
                return_values,
                min_periods=20,
                max_lag=min(20, max(0, len(values) - 1)),
            ),
            turnover=fm.compute_turnover(factor_values, min_periods=10),
            n_samples=int(valid_pairs.to_numpy().sum()),
            n_assets=len(assets),
            date_range=(
                valid_dates.min() if len(valid_dates) else None,
                valid_dates.max() if len(valid_dates) else None,
            ),
        )

    @staticmethod
    def _resolve_index(factor_data: dict[str, Any],
                       forward_returns: pd.Series) -> pd.Index:
        """Pick the index to align factor values on.

        Prefers a Series index from factor_data; falls back to the
        forward_returns index when factor_data holds plain arrays of the
        same length.
        """
        # Prefer an explicit pandas index
        for v in factor_data.values():
            if isinstance(v, (pd.Series, pd.DataFrame)):
                return v.index
        # Fall back to forward_returns index if lengths match
        n = None
        for v in factor_data.values():
            try:
                n = len(v)
                break
            except TypeError:
                continue
        if n is not None and len(forward_returns) == n:
            return forward_returns.index
        return pd.RangeIndex(n if n is not None else 0)

    def revalidate_factor(
        self,
        record: FactorRecord,
        factor_data: dict[str, Any],
        forward_returns: pd.Series,
        *,
        data_fingerprint: str | None = None,
    ) -> FactorRecord | None:
        """Recompute and persist a single factor's metrics + status."""
        if not self._is_panel_input(factor_data, forward_returns):
            raise ValueError(
                "Maintenance revalidation requires raw date-by-asset panels"
            )
        prev = record.metrics
        fresh = self._compute_panel_metrics(record, factor_data, forward_returns)
        if fresh is None:
            return None

        # These library-wide metrics are not observable from one expression.
        fresh.turnover_capacity = prev.turnover_capacity
        fresh.crowding_score = prev.crowding_score
        fresh.beta_neutral_ic = prev.beta_neutral_ic

        # Decay / failure detection relative to the previous ICIR
        prev_icir = abs(prev.icir)
        new_icir = fresh.icir
        forced_status = None
        if new_icir <= self.config.fail_icir:
            forced_status = FactorStatus.FAILED
        elif prev_icir > 0 and abs(new_icir) < prev_icir * (
                1.0 - self.config.decay_icir_drop):
            forced_status = FactorStatus.DECAYED

        # Recompute composite + grade
        fresh.composite_score = _composite_score(fresh)
        fresh.grade = _letter_grade(fresh)

        fingerprint = data_fingerprint or self._data_fingerprint(
            factor_data, forward_returns
        )
        self.storage.append_validation(
            record,
            fresh,
            context="revalidation@" + datetime.now().isoformat(),
            data_fingerprint=fingerprint,
            provenance={
                "validation_mode": "panel_rank_ic",
                "forward_days": self.config.forward_days,
                "target": "supplied_forward_returns",
            },
            forced_status=forced_status,
            auto_archive_failed=self.config.auto_archive_failed,
        )
        target: FactorLifecycleState | None = None
        reason_code = ""
        if record.lifecycle_state == FactorLifecycleState.ACTIVE:
            if record.status in (FactorStatus.FAILED, FactorStatus.ARCHIVED):
                target = FactorLifecycleState.RETIRED
                reason_code = "failed"
            elif record.status == FactorStatus.DECAYED:
                target = FactorLifecycleState.OBSERVATION
                reason_code = "decayed"
        elif (
            record.lifecycle_state == FactorLifecycleState.OBSERVATION
            and record.status in (FactorStatus.FAILED, FactorStatus.ARCHIVED)
        ):
            target = FactorLifecycleState.RETIRED
            reason_code = "failed"
        if target is not None:
            transitioned = self.lifecycle.transition(
                record.factor_id,
                target,
                reason_code=reason_code,
                reason=f"Maintenance revalidation produced {record.status.value}",
                actor="maintenance.scheduler",
                expected_version=record.lifecycle_version,
                evidence={
                    "data_fingerprint": fingerprint,
                    "metric_version": record.validation_count,
                    "previous_icir": prev.icir,
                    "validated_icir": fresh.icir,
                    "source": "maintenance_scheduler",
                },
            )
            record.lifecycle_state = transitioned.lifecycle_state
            record.lifecycle_version = transitioned.lifecycle_version
            record.updated_at = transitioned.updated_at
        return record

    def run_cycle(
        self,
        factor_data: dict[str, Any] | None = None,
        forward_returns: pd.Series | None = None,
        force: bool = False,
        days: int | None = None,
    ) -> RevalidationReport:
        """Run one revalidation cycle over all due factors."""
        report = RevalidationReport(started_at=datetime.now())

        # Allow data to come from a provider callback (background mode)
        if (factor_data is None or forward_returns is None) and self._provider is not None:
            try:
                factor_data, forward_returns = self._provider()
            except Exception as e:
                report.errors.append(f"provider: {e}")

        due = (self.storage.list_factors(limit=self.config.max_batch)
               if force else self.get_due_factors(days=days))
        report.checked = len(due)

        if factor_data is None or forward_returns is None:
            report.skipped = len(due)
            report.degraded = len(due)
            report.status = "degraded"
            report.errors.append("no data supplied")
            report.finished_at = datetime.now()
            self.last_report = report
            self.last_run_at = report.finished_at
            return report

        if not self._is_panel_input(factor_data, forward_returns):
            report.skipped = len(due)
            report.degraded = len(due)
            report.status = "degraded"
            report.errors.append(
                "raw date-by-asset panel and forward-return panel required"
            )
            report.finished_at = datetime.now()
            self.last_report = report
            self.last_run_at = report.finished_at
            return report

        try:
            report.data_fingerprint = self._data_fingerprint(
                factor_data, forward_returns
            )
        except Exception as exc:
            report.skipped = len(due)
            report.degraded = len(due)
            report.status = "degraded"
            report.errors.append(f"data fingerprint: {exc}")
            report.finished_at = datetime.now()
            self.last_report = report
            self.last_run_at = report.finished_at
            return report

        for rec in due:
            prev_icir = rec.metrics.icir
            try:
                updated = self.revalidate_factor(
                    rec,
                    factor_data,
                    forward_returns,
                    data_fingerprint=report.data_fingerprint,
                )
            except Exception as e:
                report.errors.append(f"{rec.factor_id}: {e}")
                report.skipped += 1
                report.degraded += 1
                continue
            if updated is None:
                report.skipped += 1
                report.degraded += 1
                report.errors.append(
                    f"{rec.factor_id}: insufficient valid panel periods"
                )
                continue
            report.revalidated += 1
            if updated.status == FactorStatus.DECAYED:
                report.decayed += 1
            elif updated.status in (FactorStatus.FAILED,
                                    FactorStatus.ARCHIVED):
                report.failed += 1
            elif abs(updated.metrics.icir) > abs(prev_icir):
                report.improved += 1
            else:
                report.unchanged += 1

        report.finished_at = datetime.now()
        if report.errors or report.degraded:
            report.status = "degraded"
        self.last_report = report
        self.last_run_at = report.finished_at
        logger.info("Revalidation cycle: checked=%d revalidated=%d "
                    "decayed=%d failed=%d skipped=%d",
                    report.checked, report.revalidated,
                    report.decayed, report.failed, report.skipped)
        return report

    # --------------------------------------------------------- background mode
    def start_background(
        self,
        provider: Callable[[], tuple],
        interval_seconds: int = 86400,
        run_immediately: bool = False,
    ):
        """Start a daemon thread that revalidates on a fixed interval.

        Args:
            provider: zero-arg callable returning (factor_data, forward_returns)
            interval_seconds: sleep between cycles (default 1 day)
            run_immediately: run a cycle before the first sleep
        """
        if self._thread is not None and self._thread.is_alive():
            return
        self._provider = provider
        self._stop.clear()

        def _loop():
            if run_immediately:
                try:
                    self.run_cycle(force=False)
                except Exception:
                    logger.exception("background revalidation failed")
            while not self._stop.wait(interval_seconds):
                try:
                    self.run_cycle(force=False)
                except Exception:
                    logger.exception("background revalidation failed")

        self._thread = threading.Thread(
            target=_loop, name="factor-revalidation", daemon=True)
        self._thread.start()
        logger.info("Revalidation background thread started "
                    "(interval=%ds)", interval_seconds)

    def stop_background(self, timeout: float = 5.0):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=timeout)
        self._thread = None
        logger.info("Revalidation background thread stopped")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


# --------------------------------------------------------------- helpers
def _composite_score(m: FactorMetrics) -> float:
    abs_icir = min(abs(m.icir) / 0.8, 1.0)
    stability = max(0.0, min(m.stability, 1.0))
    decay = max(0.0, min(m.decay_auc, 1.0))
    turnover_fit = max(0.0, min(1.0 - m.turnover, 1.0))
    return round(0.50 * abs_icir + 0.30 * stability +
                 0.15 * decay + 0.05 * turnover_fit, 4)


def _letter_grade(m: FactorMetrics) -> str:
    icir = abs(m.icir)
    if icir >= 0.5 and m.stability >= 0.7 and m.p_value < 0.01:
        return "A"
    if icir >= 0.3 and m.stability >= 0.5 and m.p_value < 0.05:
        return "B"
    if icir >= 0.15 and m.p_value < 0.1:
        return "C"
    if icir >= 0.05:
        return "D"
    return "F"


def run_revalidation_job(
    db_path: str,
    factor_data: dict[str, Any],
    forward_returns: pd.Series,
    config: RevalidationConfig | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """One-shot entry point for an external scheduler (cron / Celery beat)."""
    storage = FactorStorage(db_path)
    try:
        scheduler = FactorMaintenanceScheduler(storage, config)
        report = scheduler.run_cycle(
            factor_data, forward_returns, force=force)
        return report.to_dict()
    finally:
        storage.close()


__all__ = [
    "RevalidationConfig",
    "RevalidationReport",
    "FactorMaintenanceScheduler",
    "run_revalidation_job",
]
