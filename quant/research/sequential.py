"""Closed-form, append-only alpha spending across research runs."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from quant.common.reproducibility import canonical_json
from quant.research.global_ledger import (
    FAMILY_IDENTITY_FIELDS,
    GlobalResearchLedger,
    LedgerConflictError,
    _created_at,
    _decode,
    _digest,
    _identifier,
)

ALGORITHM = "linear_bonferroni_v1"


def _normalized_p_value(value: Any) -> tuple[float | None, str]:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None, repr(value)
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        return None, repr(value)
    return numeric, canonical_json(numeric)


class SequentialValidationGate:
    """Spend a predeclared family budget at most once per evaluation."""

    def __init__(self, ledger: GlobalResearchLedger):
        self.ledger = ledger

    @staticmethod
    def _plan_from_row(row: Any) -> dict[str, Any]:
        if row is None:
            raise KeyError("unknown sequential family plan")
        return GlobalResearchLedger._verify_row(row, {
            "family_id": row["family_id"],
            "trial_family": row["trial_family"],
            "declaration": _decode(row["declaration_json"]),
            "alpha": float(row["alpha"]),
            "max_tests": int(row["max_tests"]),
            "algorithm": row["algorithm"],
        })

    @staticmethod
    def _decision_from_row(row: Any) -> dict[str, Any]:
        return GlobalResearchLedger._verify_row(row, {
            "decision_id": row["decision_id"],
            "family_id": row["family_id"],
            "evaluation_id": row["evaluation_id"],
            "run_id": row["run_id"],
            "look_index": int(row["look_index"]),
            "p_value": (
                float(row["p_value"]) if row["p_value"] is not None else None
            ),
            "p_value_raw": row["p_value_raw"],
            "alpha_total": float(row["alpha_total"]),
            "max_tests": int(row["max_tests"]),
            "alpha_spent_before": float(row["alpha_spent_before"]),
            "alpha_allocation": float(row["alpha_allocation"]),
            "alpha_spent_after": float(row["alpha_spent_after"]),
            "threshold": float(row["threshold"]),
            "status": row["status"],
            "passed": bool(row["passed"]),
            "algorithm": row["algorithm"],
        })

    @staticmethod
    def _validate_declaration(declaration: Mapping[str, Any]) -> None:
        missing = [
            field for field in FAMILY_IDENTITY_FIELDS
            if declaration.get(field) in (None, "")
        ]
        if missing:
            raise ValueError(
                "sequential family declaration is missing: " + ", ".join(missing)
            )

    def declare_family(
        self,
        trial_family: str,
        declaration: Mapping[str, Any],
        *,
        alpha: float = 0.05,
        max_tests: int = 100,
        algorithm: str = ALGORITHM,
    ) -> dict[str, Any]:
        """Declare immutable family identity and budget before testing begins."""
        self._validate_declaration(declaration)
        if str(algorithm) != ALGORITHM:
            raise ValueError(
                f"unsupported alpha-spending algorithm: {algorithm}",
            )
        alpha_value = float(alpha)
        if not math.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
            raise ValueError("sequential alpha must be finite and between 0 and 1")
        if (
            isinstance(max_tests, bool)
            or isinstance(max_tests, float) and not max_tests.is_integer()
        ):
            raise ValueError("sequential max_tests must be a positive integer")
        try:
            n_tests = int(max_tests)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "sequential max_tests must be a positive integer",
            ) from exc
        if n_tests < 1 or str(max_tests).strip() != str(n_tests):
            raise ValueError("sequential max_tests must be positive")
        family_id = self.ledger.family_id(trial_family, declaration)
        family = GlobalResearchLedger._family_declaration(
            trial_family, declaration,
        )
        plan = {
            "family_id": family_id,
            "trial_family": str(trial_family),
            "declaration": family,
            "alpha": alpha_value,
            "max_tests": n_tests,
            "algorithm": ALGORITHM,
        }
        with self.ledger._write() as conn:
            self.ledger._merge_family(conn, {
                "family_id": family_id,
                "trial_family": str(trial_family),
                "declaration": family,
            })
            row = conn.execute(
                "SELECT * FROM research_sequential_family_plans WHERE family_id = ?",
                (family_id,),
            ).fetchone()
            if row is not None:
                stored = self._plan_from_row(row)
                stored_declaration = {
                    key: value
                    for key, value in stored["declaration"].items()
                    if key != "trial_family"
                }
                incoming_declaration = {
                    key: value
                    for key, value in family.items()
                    if key != "trial_family"
                }
                if (
                    stored["alpha"] != alpha_value
                    or stored["max_tests"] != n_tests
                    or stored["algorithm"] != ALGORITHM
                    or stored_declaration != incoming_declaration
                ):
                    raise LedgerConflictError(
                        "sequential family plan conflicts with its declaration",
                    )
                return stored
            prior_evaluation = conn.execute(
                "SELECT 1 FROM research_evaluations WHERE family_id = ? LIMIT 1",
                (family_id,),
            ).fetchone()
            if prior_evaluation is not None:
                raise LedgerConflictError(
                    "sequential family must be declared before evaluations",
                )
            conn.execute(
                """INSERT INTO research_sequential_family_plans (
                    family_id, trial_family, declaration_json, alpha, max_tests,
                    algorithm, payload_json, semantic_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    family_id, str(trial_family), canonical_json(family),
                    alpha_value, n_tests, ALGORITHM, canonical_json(plan),
                    _digest(plan), _created_at(),
                ),
            )
        return plan

    def evaluate(
        self,
        *,
        evaluation_id: str,
        run_id: str,
        p_value: Any,
    ) -> dict[str, Any]:
        """Record one look, or replay the original decision without new spend."""
        numeric_p, raw_p = _normalized_p_value(p_value)
        evaluation = self.ledger.get_evaluation(evaluation_id)
        family_id = str(evaluation["family_id"])
        with self.ledger._write() as conn:
            existing = conn.execute(
                """SELECT * FROM research_sequential_decisions
                WHERE family_id = ? AND evaluation_id = ?""",
                (family_id, evaluation_id),
            ).fetchone()
            if existing is not None:
                decision = self._decision_from_row(existing)
                if decision["p_value_raw"] != raw_p:
                    raise LedgerConflictError(
                        "sequential decision p_value conflicts with its replay",
                    )
                return decision

            plan_row = conn.execute(
                "SELECT * FROM research_sequential_family_plans WHERE family_id = ?",
                (family_id,),
            ).fetchone()
            plan = self._plan_from_row(plan_row)
            observations = [
                item for item in evaluation["observations"]
                if item["run_id"] == str(run_id)
            ]
            if len(observations) != 1:
                raise LedgerConflictError(
                    "sequential evaluation requires one current-run observation",
                )
            if numeric_p is not None:
                recorded_p = evaluation["metrics"].get("p_value")
                try:
                    matches = float(recorded_p) == numeric_p
                except (TypeError, ValueError, OverflowError):
                    matches = False
                if not matches:
                    raise LedgerConflictError(
                        "sequential p_value does not match the global evaluation",
                    )

            look_index = int(conn.execute(
                """SELECT COALESCE(MAX(look_index), 0) + 1 AS next_look
                FROM research_sequential_decisions WHERE family_id = ?""",
                (family_id,),
            ).fetchone()["next_look"])
            allocation = plan["alpha"] / plan["max_tests"]
            spent_before = min(look_index - 1, plan["max_tests"]) * allocation
            spent_after = min(look_index, plan["max_tests"]) * allocation
            current_allocation = (
                allocation if look_index <= plan["max_tests"] else 0.0
            )
            observation_status = str(observations[0]["status"])
            if numeric_p is None:
                status = "invalid_p_value"
            elif observation_status == "legacy_unverified":
                status = "legacy_unverified"
            elif observation_status != "ok":
                status = "evaluation_not_ok"
            elif look_index > plan["max_tests"]:
                status = "budget_exhausted"
            else:
                status = (
                    "accepted" if numeric_p <= current_allocation else "rejected"
                )
            passed = status == "accepted"
            decision = {
                "decision_id": _identifier("SEQ", {
                    "family_id": family_id,
                    "evaluation_id": evaluation_id,
                }),
                "family_id": family_id,
                "evaluation_id": evaluation_id,
                "run_id": str(run_id),
                "look_index": look_index,
                "p_value": numeric_p,
                "p_value_raw": raw_p,
                "alpha_total": plan["alpha"],
                "max_tests": plan["max_tests"],
                "alpha_spent_before": spent_before,
                "alpha_allocation": current_allocation,
                "alpha_spent_after": spent_after,
                "threshold": current_allocation,
                "status": status,
                "passed": passed,
                "algorithm": ALGORITHM,
            }
            conn.execute(
                """INSERT INTO research_sequential_decisions (
                    decision_id, family_id, evaluation_id, run_id, look_index,
                    p_value, p_value_raw, alpha_total, max_tests,
                    alpha_spent_before, alpha_allocation, alpha_spent_after,
                    threshold, status, passed, algorithm, payload_json,
                    semantic_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    decision["decision_id"], family_id, evaluation_id, str(run_id),
                    look_index, numeric_p, raw_p, plan["alpha"], plan["max_tests"],
                    spent_before, current_allocation, spent_after,
                    current_allocation, status, int(passed), ALGORITHM,
                    canonical_json(decision), _digest(decision), _created_at(),
                ),
            )
            return decision

    def replay(self, family_id: str) -> dict[str, Any]:
        """Verify and return a family plan and every immutable look."""
        with self.ledger._lock:
            conn = self.ledger._get_conn()
            plan = self._plan_from_row(conn.execute(
                "SELECT * FROM research_sequential_family_plans WHERE family_id = ?",
                (family_id,),
            ).fetchone())
            decisions = [
                self._decision_from_row(row)
                for row in conn.execute(
                    """SELECT * FROM research_sequential_decisions
                    WHERE family_id = ? ORDER BY look_index""",
                    (family_id,),
                ).fetchall()
            ]
        return {
            **plan,
            "n_decisions": len(decisions),
            "alpha_spent": (
                decisions[-1]["alpha_spent_after"] if decisions else 0.0
            ),
            "decisions": decisions,
        }


__all__ = ["ALGORITHM", "SequentialValidationGate"]
