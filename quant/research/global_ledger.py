"""Append-only cross-run research identities, outcomes and replay."""
from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quant.common.reproducibility import canonical_json
from quant.db import connect, init_all

if TYPE_CHECKING:
    from quant.research.hypothesis import HypothesisSpec


class LedgerConflictError(ValueError):
    """An immutable identity was reused with a different semantic payload."""


class LedgerIntegrityError(RuntimeError):
    """Persisted ledger columns no longer match their semantic hash."""


def _digest(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _identifier(prefix: str, payload: Any) -> str:
    return f"{prefix}-{_digest(payload)[:24]}"


def _created_at() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _decode(payload: str) -> Any:
    try:
        return json.loads(payload)
    except (TypeError, json.JSONDecodeError) as exc:
        raise LedgerIntegrityError("semantic hash payload is invalid") from exc


def _normalize_sources(source: str | Iterable[str]) -> list[str]:
    values = [source] if isinstance(source, str) else list(source)
    normalized = sorted({str(item) for item in values if str(item)})
    if not normalized:
        raise ValueError("at least one evaluation source is required")
    return normalized


FAMILY_IDENTITY_FIELDS = (
    "research_program",
    "economic_hypothesis_group",
    "universe",
    "target",
    "horizon",
    "declared_family_version",
)


def _with_hypothesis_identity(
    declaration: Mapping[str, Any] | None,
    identities: Iterable[tuple[str, str]],
) -> dict[str, Any]:
    """Bind every experiment family to the exact hypotheses it contains."""
    normalized = sorted({(str(left), str(right)) for left, right in identities})
    result = dict(declaration or {})
    if not normalized:
        return result
    existing = {
        (str(item.get("hypothesis_id")), str(item.get("hypothesis_version")))
        for item in result.get("hypothesis_identities") or []
        if isinstance(item, Mapping)
    }
    if result.get("hypothesis_id") is not None:
        existing.add((
            str(result["hypothesis_id"]),
            str(result.get("hypothesis_version")),
        ))
    if existing and existing != set(normalized):
        raise LedgerConflictError(
            "trial family hypothesis identities conflict with its declaration",
        )
    result["hypothesis_identities"] = [
        {"hypothesis_id": left, "hypothesis_version": right}
        for left, right in normalized
    ]
    if len(normalized) == 1:
        result["hypothesis_id"], result["hypothesis_version"] = normalized[0]
    return result


class GlobalResearchLedger:
    """SQLite research memory with atomic, idempotent observation merges."""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        init_all(self.db_path)
        self._conn = connect(self.db_path)
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        observation_columns = {
            row["name"]
            for row in self._conn.execute(
                "PRAGMA table_info(research_evaluation_observations)"
            ).fetchall()
        }
        if "status" not in observation_columns:
            self._conn.execute(
                "ALTER TABLE research_evaluation_observations "
                "ADD COLUMN status TEXT NOT NULL DEFAULT ''"
            )
            self._conn.commit()
        self._lock = threading.RLock()
        self._closed = False

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def _get_conn(self) -> Any:
        """Expose the store connection for storage-level contract tests."""
        if self._closed:
            raise RuntimeError("global research ledger is closed")
        return self._conn

    @contextmanager
    def _write(self) -> Iterator[Any]:
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except Exception:
                conn.rollback()
                raise
            else:
                conn.commit()

    @staticmethod
    def _verify_row(row: Any, expected: Mapping[str, Any]) -> dict[str, Any]:
        stored = _decode(row["payload_json"])
        if not isinstance(stored, dict):
            raise LedgerIntegrityError("semantic hash payload must be an object")
        current = {**stored, **expected}
        if current != stored or row["semantic_hash"] != _digest(stored):
            raise LedgerIntegrityError(
                "semantic hash mismatch for "
                f"{stored.get('evaluation_id', 'ledger row')}",
            )
        return stored

    @staticmethod
    def _family_declaration(
        trial_family: str,
        declaration: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        return {
            "trial_family": str(trial_family),
            **dict(declaration or {}),
        }

    @classmethod
    def _family_id(
        cls,
        trial_family: str,
        declaration: Mapping[str, Any] | None,
    ) -> str:
        supplied = dict(declaration or {})
        if all(
            supplied.get(field) not in (None, "")
            for field in FAMILY_IDENTITY_FIELDS
        ):
            identity = {
                field: supplied[field] for field in FAMILY_IDENTITY_FIELDS
            }
            return _identifier("FAM", identity)
        return _identifier(
            "FAM", cls._family_declaration(trial_family, declaration),
        )

    @classmethod
    def family_id(
        cls,
        trial_family: str,
        declaration: Mapping[str, Any] | None,
    ) -> str:
        """Stable identity for a declared family; display names are excluded."""
        return cls._family_id(trial_family, declaration)

    def _record_one(
        self,
        conn: Any,
        record: Mapping[str, Any],
    ) -> str:
        expression = str(record.get("expression") or "")
        parameters = dict(record.get("parameters") or {})
        canonical = record.get("canonical")
        ast_hash = record.get("ast_hash")
        if (canonical is None) != (ast_hash is None):
            raise ValueError("canonical and ast_hash must be supplied together")
        hypothesis_id = record.get("hypothesis_id")
        hypothesis_version = record.get("hypothesis_version")
        candidate_identity = {
            "parameters": parameters,
            "hypothesis_id": hypothesis_id,
            "hypothesis_version": hypothesis_version,
            **(
                {"ast_hash": str(ast_hash)}
                if ast_hash is not None
                else {"expression": expression}
            ),
        }
        candidate_id = _identifier("CAND", candidate_identity)
        candidate = {
            "candidate_id": candidate_id,
            "expression": expression,
            "canonical": str(canonical) if canonical is not None else None,
            "ast_hash": str(ast_hash) if ast_hash is not None else None,
            "parameters": parameters,
            "hypothesis_id": (
                str(hypothesis_id) if hypothesis_id is not None else None
            ),
            "hypothesis_version": (
                str(hypothesis_version)
                if hypothesis_version is not None else None
            ),
        }

        trial_family = str(record.get("trial_family") or "unknown")
        declaration = self._family_declaration(
            trial_family, record.get("family_declaration"),
        )
        family_id = self._family_id(trial_family, declaration)
        family = {
            "family_id": family_id,
            "trial_family": trial_family,
            "declaration": declaration,
        }

        evaluation_identity = {
            "candidate_id": candidate_id,
            "data_fingerprint": str(record.get("data_fingerprint") or ""),
            "validation_protocol": dict(record.get("validation_protocol") or {}),
            "code_version": record.get("code_version"),
        }
        evaluation_id = _identifier("EVAL", evaluation_identity)
        evaluation = {
            "evaluation_id": evaluation_id,
            "candidate_id": candidate_id,
            "family_id": family_id,
            **evaluation_identity,
            "evidence_snapshot_id": record.get("evidence_snapshot_id"),
            "metrics": dict(record.get("metrics") or {}),
            "status": str(record.get("status") or "ok"),
        }
        if isinstance(record.get("hypothesis_spec"), Mapping):
            evaluation["hypothesis_spec"] = dict(record["hypothesis_spec"])
        if record.get("legacy_status") is not None:
            evaluation["legacy_unverified"] = True
            evaluation["legacy_status"] = str(record["legacy_status"])

        run_id = str(record.get("run_id") or "")
        if not run_id:
            raise ValueError("run_id is required")
        if not evaluation_identity["data_fingerprint"]:
            raise ValueError("data_fingerprint is required")
        sources = _normalize_sources(record.get("source") or "unknown")
        evaluation_count = int(record.get("evaluation_count", 1))
        if evaluation_count < 1:
            raise ValueError("evaluation_count must be positive")
        source_trial_id = str(record.get("source_trial_id") or "direct")
        observation_id = _identifier("OBS", {
            "evaluation_id": evaluation_id,
            "run_id": run_id,
            "source": sources[0],
            "source_trial_id": source_trial_id,
        })
        observation = {
            "observation_id": observation_id,
            "evaluation_id": evaluation_id,
            "run_id": run_id,
            "source": sources[0],
            "sources": sources,
            "source_trial_id": source_trial_id,
            "status": evaluation["status"],
            "evaluation_count": evaluation_count,
            "cost": dict(record.get("cost") or {}),
        }

        self._merge_candidate(conn, candidate)
        self._merge_family(conn, family)
        self._merge_evaluation(conn, evaluation)
        self._merge_observation(conn, observation)
        return evaluation_id

    def _merge_candidate(self, conn: Any, candidate: Mapping[str, Any]) -> None:
        row = conn.execute(
            "SELECT * FROM research_candidates WHERE candidate_id = ?",
            (candidate["candidate_id"],),
        ).fetchone()
        if row is not None:
            self._candidate_from_row(row)
            return
        conn.execute(
            """INSERT INTO research_candidates (
                candidate_id, expression, canonical, ast_hash, parameters_json,
                hypothesis_id, hypothesis_version, payload_json, semantic_hash,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                candidate["candidate_id"], candidate["expression"],
                candidate["canonical"], candidate["ast_hash"],
                canonical_json(candidate["parameters"]),
                candidate["hypothesis_id"], candidate["hypothesis_version"],
                canonical_json(candidate), _digest(candidate), _created_at(),
            ),
        )

    def _merge_family(self, conn: Any, family: Mapping[str, Any]) -> None:
        row = conn.execute(
            "SELECT * FROM research_trial_families WHERE family_id = ?",
            (family["family_id"],),
        ).fetchone()
        if row is not None:
            self._family_from_row(row)
            return
        conn.execute(
            """INSERT INTO research_trial_families (
                family_id, trial_family, declaration_json, payload_json,
                semantic_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)""",
            (
                family["family_id"], family["trial_family"],
                canonical_json(family["declaration"]), canonical_json(family),
                _digest(family), _created_at(),
            ),
        )

    def _merge_evaluation(self, conn: Any, evaluation: Mapping[str, Any]) -> None:
        row = conn.execute(
            "SELECT * FROM research_evaluations WHERE evaluation_id = ?",
            (evaluation["evaluation_id"],),
        ).fetchone()
        if row is not None:
            stored = self._evaluation_from_row(row)
            stored_protocol = {
                key: value for key, value in stored.items() if key != "status"
            }
            incoming_protocol = {
                key: value for key, value in evaluation.items() if key != "status"
            }
            if stored_protocol != incoming_protocol:
                raise LedgerConflictError(
                    "evaluation payload conflicts with an existing evaluation",
                )
            return
        conn.execute(
            """INSERT INTO research_evaluations (
                evaluation_id, candidate_id, family_id, data_fingerprint,
                validation_protocol_json, code_version_json,
                evidence_snapshot_id, metrics_json, status, payload_json,
                semantic_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                evaluation["evaluation_id"], evaluation["candidate_id"],
                evaluation["family_id"], evaluation["data_fingerprint"],
                canonical_json(evaluation["validation_protocol"]),
                canonical_json(evaluation["code_version"]),
                evaluation["evidence_snapshot_id"],
                canonical_json(evaluation["metrics"]), evaluation["status"],
                canonical_json(evaluation), _digest(evaluation), _created_at(),
            ),
        )

    def _merge_observation(self, conn: Any, observation: Mapping[str, Any]) -> None:
        row = conn.execute(
            """SELECT * FROM research_evaluation_observations
            WHERE observation_id = ?""",
            (observation["observation_id"],),
        ).fetchone()
        if row is not None:
            stored = self._observation_from_row(row)
            if not stored["status"]:
                stored["status"] = observation["status"]
            if stored != observation:
                raise LedgerConflictError(
                    "observation payload conflicts with an existing observation",
                )
            return
        conn.execute(
            """INSERT INTO research_evaluation_observations (
                observation_id, evaluation_id, run_id, source, sources_json,
                source_trial_id, status, evaluation_count, cost_json, payload_json,
                semantic_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                observation["observation_id"], observation["evaluation_id"],
                observation["run_id"], observation["source"],
                canonical_json(observation["sources"]),
                observation["source_trial_id"], observation["status"],
                observation["evaluation_count"],
                canonical_json(observation["cost"]), canonical_json(observation),
                _digest(observation), _created_at(),
            ),
        )

    def record_evaluation(
        self,
        *,
        expression: str,
        parameters: Mapping[str, Any],
        trial_family: str,
        run_id: str,
        source: str | Iterable[str],
        data_fingerprint: str,
        code_version: Any,
        canonical: str | None = None,
        ast_hash: str | None = None,
        source_trial_id: str = "direct",
        evidence_snapshot_id: str | None = None,
        metrics: Mapping[str, Any] | None = None,
        cost: Mapping[str, Any] | None = None,
        status: str = "ok",
        validation_protocol: Mapping[str, Any] | None = None,
        family_declaration: Mapping[str, Any] | None = None,
        hypothesis_id: str | None = None,
        hypothesis_version: str | None = None,
        hypothesis_spec: Mapping[str, Any] | None = None,
        evaluation_count: int = 1,
        legacy_status: str | None = None,
    ) -> dict[str, Any]:
        """Merge one actual evaluation and return its complete replay view."""
        if hypothesis_spec is not None:
            hypothesis_id = hypothesis_id or str(
                hypothesis_spec.get("hypothesis_id") or "",
            ) or None
            hypothesis_version = hypothesis_version or str(
                hypothesis_spec.get("hypothesis_version") or "",
            ) or None
        if hypothesis_id is not None or hypothesis_version is not None:
            if not hypothesis_id or not hypothesis_version:
                raise ValueError(
                    "hypothesis_id and hypothesis_version must be supplied together",
                )
            family_declaration = _with_hypothesis_identity(
                family_declaration,
                [(hypothesis_id, hypothesis_version)],
            )
        record = dict(locals())
        record.pop("self", None)
        with self._write() as conn:
            evaluation_id = self._record_one(conn, record)
        return self.get_evaluation(evaluation_id)

    def ingest_trial_ledger(
        self,
        payload: Mapping[str, Any],
        *,
        run_id: str,
        data_fingerprint: str,
        code_version: Any,
        evidence_snapshot_id: str | None = None,
        validation_protocol: Mapping[str, Any] | None = None,
        family_declaration: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically import every declared trial, including negative outcomes."""
        trial_family = str(payload.get("trial_family") or "unknown")
        trials = list(payload.get("trials") or [])
        records: list[dict[str, Any]] = []
        identities = {
            (str(item.get("hypothesis_id")), str(item.get("hypothesis_version")))
            for item in trials
            if item.get("hypothesis_id") is not None
            and item.get("hypothesis_version") is not None
        }
        family_declaration = _with_hypothesis_identity(
            family_declaration,
            identities,
        )
        for index, raw in enumerate(trials):
            item = dict(raw)
            count = int(item.get("evaluation_count", 1))
            metrics = dict(item.get("metrics") or {})
            for key in ("p_value", "n_periods"):
                if key in item:
                    metrics[key] = item[key]
            if isinstance(item.get("hypothesis_verdict"), Mapping):
                metrics["hypothesis_verdict"] = dict(item["hypothesis_verdict"])
            cost = dict(item.get("cost") or {})
            cost["evaluation_count"] = count
            records.append({
                "expression": str(item.get("expression") or ""),
                "canonical": item.get("canonical"),
                "ast_hash": item.get("ast_hash"),
                "parameters": dict(item.get("parameters") or {}),
                "trial_family": trial_family,
                "family_declaration": family_declaration,
                "run_id": run_id,
                "source": item.get("sources") or item.get("source") or "unknown",
                "source_trial_id": str(
                    item.get("trial_id") or f"local-{index}",
                ),
                "data_fingerprint": data_fingerprint,
                "code_version": code_version,
                "evidence_snapshot_id": evidence_snapshot_id,
                "metrics": metrics,
                "cost": cost,
                "status": str(item.get("status") or "ok"),
                "validation_protocol": validation_protocol,
                "hypothesis_id": item.get("hypothesis_id"),
                "hypothesis_version": item.get("hypothesis_version"),
                "hypothesis_spec": item.get("hypothesis_spec"),
                "evaluation_count": count,
            })
        with self._write() as conn:
            evaluation_ids = [
                self._record_one(conn, record) for record in records
            ]
        return {
            "trial_family": trial_family,
            "family_id": self._family_id(trial_family, family_declaration),
            "run_id": run_id,
            "data_fingerprint": data_fingerprint,
            "code_version": code_version,
            "evidence_snapshot_id": evidence_snapshot_id,
            "coverage_status": str(payload.get("coverage_status") or "unknown"),
            "n_trials": len(records),
            "n_evaluations": sum(
                int(record["evaluation_count"]) for record in records
            ),
            "evaluation_ids": evaluation_ids,
        }

    def record_hypothesis_outcome(
        self,
        spec: HypothesisSpec,
        *,
        metrics: Mapping[str, Any],
        expression: str,
        parameters: Mapping[str, Any],
        trial_family: str,
        run_id: str,
        source: str | Iterable[str],
        data_fingerprint: str,
        code_version: Any,
        canonical: str | None = None,
        ast_hash: str | None = None,
        evidence_snapshot_id: str | None = None,
        validation_protocol: Mapping[str, Any] | None = None,
        family_declaration: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate and persist a versioned hypothesis verdict atomically."""
        from quant.research.hypothesis import evaluate_falsification

        verdict = evaluate_falsification(spec, metrics)
        recorded_metrics = dict(metrics)
        recorded_metrics["hypothesis_verdict"] = verdict.to_dict()
        return self.record_evaluation(
            expression=expression,
            parameters=parameters,
            trial_family=trial_family,
            run_id=run_id,
            source=source,
            data_fingerprint=data_fingerprint,
            code_version=code_version,
            canonical=canonical,
            ast_hash=ast_hash,
            evidence_snapshot_id=evidence_snapshot_id,
            metrics=recorded_metrics,
            status=verdict.status,
            validation_protocol=validation_protocol,
            family_declaration=family_declaration,
            hypothesis_id=spec.hypothesis_id,
            hypothesis_version=spec.hypothesis_version,
            hypothesis_spec=spec.to_dict(),
        )

    def import_legacy(
        self,
        *,
        status: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Import historical claims without upgrading their verification status."""
        return self.record_evaluation(
            **kwargs,
            status="legacy_unverified",
            legacy_status=status,
        )

    @classmethod
    def _candidate_from_row(cls, row: Any) -> dict[str, Any]:
        return cls._verify_row(row, {
            "candidate_id": row["candidate_id"],
            "expression": row["expression"],
            "canonical": row["canonical"],
            "ast_hash": row["ast_hash"],
            "parameters": _decode(row["parameters_json"]),
            "hypothesis_id": row["hypothesis_id"],
            "hypothesis_version": row["hypothesis_version"],
        })

    @classmethod
    def _family_from_row(cls, row: Any) -> dict[str, Any]:
        return cls._verify_row(row, {
            "family_id": row["family_id"],
            "trial_family": row["trial_family"],
            "declaration": _decode(row["declaration_json"]),
        })

    @classmethod
    def _evaluation_from_row(cls, row: Any) -> dict[str, Any]:
        return cls._verify_row(row, {
            "evaluation_id": row["evaluation_id"],
            "candidate_id": row["candidate_id"],
            "family_id": row["family_id"],
            "data_fingerprint": row["data_fingerprint"],
            "validation_protocol": _decode(row["validation_protocol_json"]),
            "code_version": _decode(row["code_version_json"]),
            "evidence_snapshot_id": row["evidence_snapshot_id"],
            "metrics": _decode(row["metrics_json"]),
            "status": row["status"],
        })

    @classmethod
    def _observation_from_row(cls, row: Any) -> dict[str, Any]:
        expected = {
            "observation_id": row["observation_id"],
            "evaluation_id": row["evaluation_id"],
            "run_id": row["run_id"],
            "source": row["source"],
            "sources": _decode(row["sources_json"]),
            "source_trial_id": row["source_trial_id"],
            "evaluation_count": row["evaluation_count"],
            "cost": _decode(row["cost_json"]),
        }
        if row["status"]:
            expected["status"] = row["status"]
        stored = cls._verify_row(row, expected)
        stored.setdefault("status", row["status"])
        return stored

    def _hydrate(self, conn: Any, evaluation_id: str) -> dict[str, Any]:
        row = conn.execute(
            "SELECT * FROM research_evaluations WHERE evaluation_id = ?",
            (evaluation_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown research evaluation: {evaluation_id}")
        evaluation = self._evaluation_from_row(row)
        candidate_row = conn.execute(
            "SELECT * FROM research_candidates WHERE candidate_id = ?",
            (row["candidate_id"],),
        ).fetchone()
        candidate = self._candidate_from_row(candidate_row)
        family_row = conn.execute(
            "SELECT * FROM research_trial_families WHERE family_id = ?",
            (row["family_id"],),
        ).fetchone()
        family = self._family_from_row(family_row)
        observation_rows = conn.execute(
            """SELECT * FROM research_evaluation_observations
            WHERE evaluation_id = ?
            ORDER BY run_id, source, source_trial_id, observation_id""",
            (evaluation_id,),
        ).fetchall()
        observations = [
            self._observation_from_row(observation)
            for observation in observation_rows
        ]
        for observation in observations:
            if not observation["status"]:
                observation["status"] = evaluation["status"]
        statuses = sorted({item["status"] for item in observations})
        return {
            **evaluation,
            "status": statuses[0] if len(statuses) == 1 else "mixed",
            "statuses": statuses,
            "expression": candidate["expression"],
            "canonical": candidate["canonical"],
            "ast_hash": candidate["ast_hash"],
            "parameters": candidate["parameters"],
            "hypothesis_id": candidate["hypothesis_id"],
            "hypothesis_version": candidate["hypothesis_version"],
            "hypothesis_spec": evaluation.get("hypothesis_spec"),
            "trial_family": family["trial_family"],
            "family_declaration": family["declaration"],
            "run_ids": sorted({item["run_id"] for item in observations}),
            "sources": sorted({
                source
                for item in observations
                for source in item["sources"]
            }),
            "evaluation_count": sum(
                int(item["evaluation_count"]) for item in observations
            ),
            "observations": observations,
        }

    def get_evaluation(self, evaluation_id: str) -> dict[str, Any]:
        with self._lock:
            return self._hydrate(self._get_conn(), evaluation_id)

    def _select(
        self,
        *,
        candidate_id: str | None = None,
        run_id: str | None = None,
        status: str | None = None,
        ast_hash: str | None = None,
        trial_family: str | None = None,
        evidence_snapshot_id: str | None = None,
        hypothesis_id: str | None = None,
        hypothesis_version: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[str] = []
        for clause, value in (
            ("e.candidate_id = ?", candidate_id),
            ("e.evidence_snapshot_id = ?", evidence_snapshot_id),
            ("c.ast_hash = ?", ast_hash),
            ("f.trial_family = ?", trial_family),
            ("c.hypothesis_id = ?", hypothesis_id),
            ("c.hypothesis_version = ?", hypothesis_version),
        ):
            if value is not None:
                clauses.append(clause)
                values.append(value)
        if run_id is not None:
            clauses.append(
                """EXISTS (
                    SELECT 1 FROM research_evaluation_observations o
                    WHERE o.evaluation_id = e.evaluation_id AND o.run_id = ?
                )""",
            )
            values.append(run_id)
        if status is not None:
            clauses.append(
                """EXISTS (
                    SELECT 1 FROM research_evaluation_observations o
                    WHERE o.evaluation_id = e.evaluation_id AND o.status = ?
                )""",
            )
            values.append(status)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        query = (
            "SELECT e.evaluation_id FROM research_evaluations e "
            "JOIN research_candidates c ON c.candidate_id = e.candidate_id "
            "JOIN research_trial_families f ON f.family_id = e.family_id"
            f"{where} ORDER BY e.evaluation_id"
        )
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(query, values).fetchall()
            return [self._hydrate(conn, row["evaluation_id"]) for row in rows]

    def list_evaluations(
        self,
        *,
        candidate_id: str | None = None,
        run_id: str | None = None,
        status: str | None = None,
        hypothesis_id: str | None = None,
        hypothesis_version: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._select(
            candidate_id=candidate_id, run_id=run_id, status=status,
            hypothesis_id=hypothesis_id,
            hypothesis_version=hypothesis_version,
        )

    def replay(
        self,
        *,
        ast_hash: str | None = None,
        trial_family: str | None = None,
        evidence_snapshot_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Replay selected records while verifying every semantic hash."""
        return self._select(
            ast_hash=ast_hash,
            trial_family=trial_family,
            evidence_snapshot_id=evidence_snapshot_id,
        )


__all__ = ["GlobalResearchLedger", "LedgerConflictError", "LedgerIntegrityError"]
