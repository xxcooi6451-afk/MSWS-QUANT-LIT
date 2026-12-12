"""Deployment lifecycle for researched, simulated and active factors."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

from quant.factors.mining.factor_library.models import (
    FactorLifecycleState,
    FactorRecord,
    FactorStatus,
)

if TYPE_CHECKING:
    from quant.factors.mining.factor_library.storage import FactorStorage


@dataclass(frozen=True)
class FactorLifecycleConfig:
    min_simulation_days: int = 20
    min_simulation_validations: int = 2
    min_champion_increment: float = 0.05
    min_recovery_improvement: float = 0.0

    def __post_init__(self) -> None:
        if self.min_simulation_days < 0:
            raise ValueError("min_simulation_days must be non-negative")
        if self.min_simulation_validations < 1:
            raise ValueError("min_simulation_validations must be positive")
        if self.min_champion_increment < 0:
            raise ValueError("min_champion_increment must be non-negative")
        if self.min_recovery_improvement < 0:
            raise ValueError("min_recovery_improvement must be non-negative")


@dataclass(frozen=True)
class LifecycleApproval:
    approval_id: str
    approved_by: str
    scope: str
    approved_at: datetime
    expires_at: datetime | None = None


class LifecycleTransitionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


_ALLOWED = {
    FactorLifecycleState.RESEARCH: {
        FactorLifecycleState.SIMULATION,
        FactorLifecycleState.RETIRED,
    },
    FactorLifecycleState.SIMULATION: {
        FactorLifecycleState.ACTIVE,
        FactorLifecycleState.RETIRED,
    },
    FactorLifecycleState.ACTIVE: {
        FactorLifecycleState.OBSERVATION,
        FactorLifecycleState.RETIRED,
    },
    FactorLifecycleState.OBSERVATION: {
        FactorLifecycleState.ACTIVE,
        FactorLifecycleState.RETIRED,
    },
    FactorLifecycleState.RETIRED: {FactorLifecycleState.RESEARCH},
}


class FactorLifecycleManager:
    def __init__(
        self,
        storage: FactorStorage,
        config: FactorLifecycleConfig | None = None,
    ):
        self.storage = storage
        self.config = config or FactorLifecycleConfig()

    def history(self, factor_id: str) -> list[dict[str, Any]]:
        return self.storage.list_lifecycle_history(factor_id)

    def replay(self, factor_id: str) -> FactorLifecycleState:
        """Validate the versioned event chain and reconstruct its current state."""
        with self.storage.transaction() as conn:
            record = self._load(conn, factor_id)
            rows = conn.execute(
                "SELECT version, from_state, to_state "
                "FROM factor_lifecycle_history WHERE factor_id = ? "
                "ORDER BY version",
                (factor_id,),
            ).fetchall()
            if not rows:
                raise LifecycleTransitionError(
                    "history_version", "lifecycle registration event is missing"
                )

            state: FactorLifecycleState | None = None
            for expected_version, row in enumerate(rows):
                if int(row["version"]) != expected_version:
                    raise LifecycleTransitionError(
                        "history_version", "lifecycle versions must be contiguous"
                    )
                try:
                    target = FactorLifecycleState(row["to_state"])
                except ValueError as exc:
                    raise LifecycleTransitionError(
                        "history_state", "lifecycle history contains an unknown state"
                    ) from exc
                if expected_version == 0:
                    if (
                        row["from_state"] is not None
                        or target != FactorLifecycleState.RESEARCH
                    ):
                        raise LifecycleTransitionError(
                            "history_chain", "invalid lifecycle registration event"
                        )
                elif (
                    state is None
                    or row["from_state"] != state.value
                    or target not in _ALLOWED.get(state, set())
                ):
                    raise LifecycleTransitionError(
                        "history_chain", "lifecycle events do not form a valid chain"
                    )
                state = target

            assert state is not None
            if (
                record.lifecycle_state != state
                or record.lifecycle_version != len(rows) - 1
            ):
                raise LifecycleTransitionError(
                    "history_state",
                    "factor summary does not match replayed lifecycle history",
                )
            return state

    def _load(self, conn: Any, factor_id: str) -> FactorRecord:
        row = conn.execute(
            "SELECT * FROM factors WHERE factor_id = ?", (factor_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown factor: {factor_id}")
        return self.storage._row_to_record(row)

    @staticmethod
    def _approval(
        approval: LifecycleApproval | None,
        scope: str,
        now: datetime,
    ) -> None:
        if approval is None or not approval.approval_id:
            raise LifecycleTransitionError(
                "approval_required", f"{scope} approval is required"
            )
        if approval.scope != scope:
            raise LifecycleTransitionError(
                "approval_scope",
                f"approval scope must be {scope}, got {approval.scope}",
            )
        if not approval.approved_by:
            raise LifecycleTransitionError(
                "approval_invalid", "approved_by is required"
            )
        if approval.approved_at > now:
            raise LifecycleTransitionError(
                "approval_time", "approval cannot be dated in the future"
            )
        if approval.expires_at is not None and approval.expires_at < now:
            raise LifecycleTransitionError(
                "approval_expired", "approval has expired"
            )

    @staticmethod
    def _require_promotable_status(record: FactorRecord) -> None:
        if record.status in {
            FactorStatus.FAILED,
            FactorStatus.ARCHIVED,
            FactorStatus.PENDING,
        }:
            raise LifecycleTransitionError(
                "validation_status",
                f"latest validation status {record.status.value} cannot be promoted",
            )

    @staticmethod
    def _state_event(
        conn: Any, factor_id: str, state: FactorLifecycleState
    ) -> tuple[Any, dict[str, Any]]:
        row = conn.execute(
            "SELECT * FROM factor_lifecycle_history WHERE factor_id = ? "
            "AND to_state = ? ORDER BY version DESC LIMIT 1",
            (factor_id, state.value),
        ).fetchone()
        if row is None:
            raise LifecycleTransitionError(
                "transition_evidence", f"missing {state.value} transition evidence"
            )
        return row, json.loads(row["evidence_json"])

    def _simulation_evidence(
        self,
        conn: Any,
        record: FactorRecord,
        now: datetime,
    ) -> dict[str, Any]:
        event, evidence = self._state_event(
            conn, record.factor_id, FactorLifecycleState.SIMULATION
        )
        started = datetime.fromisoformat(event["occurred_at"])
        observation_days = (now - started).total_seconds() / 86400
        if observation_days < self.config.min_simulation_days:
            raise LifecycleTransitionError(
                "observation_period",
                "minimum simulation observation period has not elapsed",
            )
        since_version = int(evidence.get("metric_version", 0))
        fingerprints = {
            row[0]
            for row in conn.execute(
                "SELECT data_fingerprint FROM factor_metric_history "
                "WHERE factor_id = ? AND metric_version > ?",
                (record.factor_id, since_version),
            ).fetchall()
        }
        if len(fingerprints) < self.config.min_simulation_validations:
            raise LifecycleTransitionError(
                "observation_validations",
                "insufficient distinct simulation validation windows",
            )
        return {
            "simulation_started_at": event["occurred_at"],
            "observation_days": observation_days,
            "observation_fingerprints": len(fingerprints),
        }

    def _check_champion(
        self, conn: Any, record: FactorRecord
    ) -> None:
        if not record.lifecycle_group:
            return
        champion = conn.execute(
            "SELECT factor_id FROM factors WHERE lifecycle_group = ? "
            "AND lifecycle_state = 'active' AND factor_id <> ? LIMIT 1",
            (record.lifecycle_group, record.factor_id),
        ).fetchone()
        if champion is not None:
            raise LifecycleTransitionError(
                "champion_exists",
                "an active champion already exists; use replace_champion",
            )

    def _recovery_evidence(
        self,
        conn: Any,
        record: FactorRecord,
        source: FactorLifecycleState,
    ) -> dict[str, Any]:
        _event, evidence = self._state_event(conn, record.factor_id, source)
        since_version = int(evidence.get("metric_version", 0))
        row = conn.execute(
            "SELECT metric_version, data_fingerprint, metrics_json "
            "FROM factor_metric_history WHERE factor_id = ? "
            "AND metric_version > ? ORDER BY metric_version DESC LIMIT 1",
            (record.factor_id, since_version),
        ).fetchone()
        if row is None:
            raise LifecycleTransitionError(
                "recovery_validation",
                "a fresh validation after the transition is required",
            )
        baseline = float(evidence.get("baseline_icir", 0.0))
        latest = float(json.loads(row["metrics_json"]).get("icir", 0.0))
        required = max(
            0.0,
            baseline + abs(baseline) * self.config.min_recovery_improvement,
        )
        if latest <= required:
            raise LifecycleTransitionError(
                "recovery_not_improved",
                "fresh validation has not improved beyond the baseline",
            )
        return {
            "baseline_icir": baseline,
            "recovery_icir": latest,
            "recovery_fingerprint": row["data_fingerprint"],
            "recovery_metric_version": row["metric_version"],
        }

    def _preconditions(
        self,
        conn: Any,
        record: FactorRecord,
        target: FactorLifecycleState,
        *,
        reason_code: str,
        actor: str,
        approval: LifecycleApproval | None,
        now: datetime,
    ) -> dict[str, Any]:
        source = record.lifecycle_state
        if (
            source == FactorLifecycleState.RESEARCH
            and target == FactorLifecycleState.SIMULATION
        ):
            validations = conn.execute(
                "SELECT COUNT(*) FROM factor_metric_history WHERE factor_id = ?",
                (record.factor_id,),
            ).fetchone()[0]
            if not validations:
                raise LifecycleTransitionError(
                    "validation_required", "research validation is required"
                )
            self._require_promotable_status(record)
            self._approval(approval, "simulation", now)
        elif (
            source == FactorLifecycleState.SIMULATION
            and target == FactorLifecycleState.ACTIVE
        ):
            self._require_promotable_status(record)
            self._approval(approval, "active", now)
            evidence = self._simulation_evidence(conn, record, now)
            self._check_champion(conn, record)
            return evidence
        elif (
            source == FactorLifecycleState.OBSERVATION
            and target == FactorLifecycleState.ACTIVE
        ):
            self._approval(approval, "active", now)
            evidence = self._recovery_evidence(conn, record, source)
            self._require_promotable_status(record)
            return evidence
        elif (
            source == FactorLifecycleState.RETIRED
            and target == FactorLifecycleState.RESEARCH
        ):
            self._approval(approval, "revive", now)
            evidence = self._recovery_evidence(conn, record, source)
            self._require_promotable_status(record)
            return evidence
        elif target == FactorLifecycleState.RETIRED:
            automatic = (
                actor == "maintenance.scheduler"
                and reason_code in {"decayed", "failed"}
            )
            if not automatic:
                self._approval(approval, "retire", now)
        return {}

    @staticmethod
    def _append_event(
        conn: Any,
        record: FactorRecord,
        source: FactorLifecycleState,
        target: FactorLifecycleState,
        *,
        reason_code: str,
        reason: str,
        actor: str,
        approval: LifecycleApproval | None,
        now: datetime,
        evidence: dict[str, Any],
    ) -> None:
        version = record.lifecycle_version
        event_id = hashlib.sha256(
            f"{record.factor_id}|{version}|{now.isoformat()}|{reason_code}".encode()
        ).hexdigest()
        conn.execute(
            "INSERT INTO factor_lifecycle_history ("
            "event_id, factor_id, version, from_state, to_state, reason_code, "
            "reason, actor, approval_id, approved_by, approval_scope, "
            "approved_at, occurred_at, evidence_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                record.factor_id,
                version,
                source.value,
                target.value,
                reason_code,
                reason,
                actor,
                approval.approval_id if approval else None,
                approval.approved_by if approval else None,
                approval.scope if approval else None,
                approval.approved_at.isoformat() if approval else None,
                now.isoformat(),
                json.dumps(evidence, default=str, sort_keys=True),
            ),
        )

    def _apply(
        self,
        conn: Any,
        record: FactorRecord,
        target: FactorLifecycleState,
        *,
        reason_code: str,
        reason: str,
        actor: str,
        approval: LifecycleApproval | None,
        now: datetime,
        evidence: dict[str, Any],
    ) -> FactorRecord:
        source = record.lifecycle_state
        record.lifecycle_state = target
        record.lifecycle_version += 1
        record.updated_at = now
        payload = dict(evidence)
        payload.setdefault("metric_version", record.validation_count)
        if target in {FactorLifecycleState.OBSERVATION, FactorLifecycleState.RETIRED}:
            payload.setdefault("baseline_icir", record.metrics.icir)
        self.storage._persist_row(
            conn, record, self.storage._record_to_row(record), include_lifecycle=True
        )
        self._append_event(
            conn,
            record,
            source,
            target,
            reason_code=reason_code,
            reason=reason,
            actor=actor,
            approval=approval,
            now=now,
            evidence=payload,
        )
        return record

    def transition(
        self,
        factor_id: str,
        target: FactorLifecycleState,
        *,
        reason_code: str,
        reason: str,
        actor: str,
        approval: LifecycleApproval | None = None,
        now: datetime | None = None,
        evidence: dict[str, Any] | None = None,
        expected_version: int | None = None,
    ) -> FactorRecord:
        if not reason_code.strip() or not reason.strip() or not actor.strip():
            raise ValueError("reason_code, reason and actor are required")
        occurred_at = now or datetime.now()
        with self.storage.transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            record = self._load(conn, factor_id)
            if (
                expected_version is not None
                and record.lifecycle_version != expected_version
            ):
                raise LifecycleTransitionError(
                    "version_conflict", "factor lifecycle version has changed"
                )
            if target not in _ALLOWED.get(record.lifecycle_state, set()):
                raise LifecycleTransitionError(
                    "invalid_transition",
                    f"cannot transition {record.lifecycle_state.value} "
                    f"to {target.value}",
                )
            checked = self._preconditions(
                conn,
                record,
                target,
                reason_code=reason_code,
                actor=actor,
                approval=approval,
                now=occurred_at,
            )
            return self._apply(
                conn,
                record,
                target,
                reason_code=reason_code,
                reason=reason,
                actor=actor,
                approval=approval,
                now=occurred_at,
                evidence={**dict(evidence or {}), **checked},
            )

    def archive(
        self,
        factor_id: str,
        *,
        reason: str,
        actor: str,
        approval: LifecycleApproval | None = None,
        now: datetime | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> FactorRecord:
        return self.transition(
            factor_id,
            FactorLifecycleState.RETIRED,
            reason_code="manual_archive",
            reason=reason,
            actor=actor,
            approval=approval,
            now=now,
            evidence=evidence,
        )

    @staticmethod
    def _comparison_metrics(
        conn: Any,
        factor_id: str,
        data_fingerprint: str,
    ) -> dict[str, Any]:
        row = conn.execute(
            "SELECT data_fingerprint, metrics_json FROM factor_metric_history "
            "WHERE factor_id = ? ORDER BY metric_version DESC LIMIT 1",
            (factor_id,),
        ).fetchone()
        if row is None or row["data_fingerprint"] != data_fingerprint:
            raise LifecycleTransitionError(
                "comparison_fingerprint",
                "both factors' latest validations need the comparison fingerprint",
            )
        return dict(json.loads(row["metrics_json"]))

    def replace_champion(
        self,
        champion_id: str,
        challenger_id: str,
        *,
        data_fingerprint: str,
        sample_count: int,
        actor: str,
        approval: LifecycleApproval | None = None,
        now: datetime | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> tuple[FactorRecord, FactorRecord]:
        if champion_id == challenger_id:
            raise ValueError("champion and challenger must be different")
        if not data_fingerprint:
            raise ValueError("data_fingerprint is required")
        if sample_count <= 0:
            raise ValueError("sample_count must be positive")
        if not actor.strip():
            raise ValueError("actor is required")
        occurred_at = now or datetime.now()
        with self.storage.transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            champion = self._load(conn, champion_id)
            challenger = self._load(conn, challenger_id)
            if (
                champion.lifecycle_state != FactorLifecycleState.ACTIVE
                or challenger.lifecycle_state != FactorLifecycleState.SIMULATION
            ):
                raise LifecycleTransitionError(
                    "replacement_state",
                    "replacement requires an active champion and simulated challenger",
                )
            if (
                not champion.lifecycle_group
                or champion.lifecycle_group != challenger.lifecycle_group
            ):
                raise LifecycleTransitionError(
                    "comparison_group",
                    "champion and challenger must share a lifecycle group",
                )
            self._require_promotable_status(challenger)
            self._approval(approval, "active", occurred_at)
            champion_metrics = self._comparison_metrics(
                conn, champion_id, data_fingerprint
            )
            challenger_metrics = self._comparison_metrics(
                conn, challenger_id, data_fingerprint
            )
            champion_score = float(champion_metrics.get("composite_score", 0.0))
            challenger_score = float(challenger_metrics.get("composite_score", 0.0))
            increment = challenger_score - champion_score
            if not all(
                math.isfinite(value)
                for value in (champion_score, challenger_score, increment)
            ):
                raise LifecycleTransitionError(
                    "comparison_metrics", "champion comparison scores must be finite"
                )
            if increment <= 0.0 or increment < self.config.min_champion_increment:
                raise LifecycleTransitionError(
                    "insufficient_increment",
                    "challenger does not provide enough incremental value",
                )
            observation = self._simulation_evidence(conn, challenger, occurred_at)
            comparison = {
                "champion_id": champion_id,
                "challenger_id": challenger_id,
                "data_fingerprint": data_fingerprint,
                "sample_count": sample_count,
                "champion_score": champion_score,
                "challenger_score": challenger_score,
                "incremental_value": increment,
            }
            replaced = self._apply(
                conn,
                champion,
                FactorLifecycleState.OBSERVATION,
                reason_code="champion_replaced",
                reason="Challenger provided positive incremental value",
                actor=actor,
                approval=approval,
                now=occurred_at,
                evidence={**dict(evidence or {}), "comparison": comparison},
            )
            promoted = self._apply(
                conn,
                challenger,
                FactorLifecycleState.ACTIVE,
                reason_code="champion_promotion",
                reason="Challenger replaced the previous champion",
                actor=actor,
                approval=approval,
                now=occurred_at,
                evidence={
                    **dict(evidence or {}),
                    **observation,
                    "comparison": comparison,
                },
            )
            return replaced, promoted
