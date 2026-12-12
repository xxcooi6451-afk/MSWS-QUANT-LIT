"""Versioned economic hypotheses with deterministic PIT and falsification gates."""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from quant.common.reproducibility import canonical_json

if TYPE_CHECKING:
    from quant.evidence import EvidenceBundle, EvidenceStore
    from quant.research.global_ledger import GlobalResearchLedger

HYPOTHESIS_SCHEMA_VERSION = "hypothesis-spec-v1"
_EXPECTED_SIGNS = frozenset({"positive", "negative"})
_CONDITION_OPERATORS = frozenset({"<", "<=", ">", ">=", "=="})
_CONDITION_METRICS = frozenset({
    "oos.ic_mean",
    "oos.icir",
    "oos.p_value",
    "final_holdout.ic_mean",
    "final_holdout.icir",
    "final_holdout.p_value",
    "fdr_q",
    "net_utility",
    "turnover",
})
_VERSION_RE = re.compile(r"v[1-9]\d*")
_KNOWN_FIELDS = frozenset({
    "mechanism",
    "evidence_ids",
    "data_snapshot_id",
    "expected_sign",
    "universe_id",
    "horizon",
    "regime",
    "cost_model",
    "falsification_conditions",
    "invalidation_conditions",
    "hypothesis_version",
    "revision_of",
    "revision_reason",
    "features",
})


def _digest(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _text(value: Any) -> str:
    return str(value or "").strip()


def _conditions_payload(
    conditions: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [dict(condition) for condition in conditions]


@dataclass(frozen=True)
class HypothesisSpec:
    """An untrusted draft until a :class:`HypothesisValidator` approves it."""

    mechanism: str = ""
    evidence_ids: tuple[str, ...] = ()
    data_snapshot_id: str = ""
    expected_sign: str = ""
    universe_id: str = ""
    horizon: int = 0
    regime: str = ""
    cost_model: Mapping[str, Any] = field(default_factory=dict)
    falsification_conditions: tuple[Mapping[str, Any], ...] = ()
    invalidation_conditions: tuple[str, ...] = ()
    hypothesis_version: str = "v1"
    revision_of: str | None = None
    revision_reason: str = ""
    features: tuple[str, ...] = ()
    schema_version: str = field(init=False, default=HYPOTHESIS_SCHEMA_VERSION)
    status: Literal["draft", "ready"] = field(init=False, default="draft")
    validation_errors: tuple[str, ...] = field(init=False, default=())
    ignored_fields: tuple[str, ...] = field(init=False, default=())
    hypothesis_id: str = field(init=False)
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mechanism", _text(self.mechanism))
        object.__setattr__(
            self,
            "evidence_ids",
            tuple(sorted({
                _text(item) for item in self.evidence_ids if _text(item)
            })),
        )
        object.__setattr__(self, "data_snapshot_id", _text(self.data_snapshot_id))
        object.__setattr__(self, "expected_sign", _text(self.expected_sign).lower())
        object.__setattr__(self, "universe_id", _text(self.universe_id))
        object.__setattr__(self, "regime", _text(self.regime))
        object.__setattr__(
            self, "cost_model", MappingProxyType(dict(self.cost_model)),
        )
        object.__setattr__(
            self,
            "falsification_conditions",
            tuple(
                MappingProxyType(dict(item))
                for item in self.falsification_conditions
            ),
        )
        object.__setattr__(
            self,
            "invalidation_conditions",
            tuple(_text(item) for item in self.invalidation_conditions if _text(item)),
        )
        object.__setattr__(self, "hypothesis_version", _text(self.hypothesis_version))
        object.__setattr__(
            self, "revision_of", _text(self.revision_of) or None,
        )
        object.__setattr__(self, "revision_reason", _text(self.revision_reason))
        object.__setattr__(
            self,
            "features",
            tuple(sorted({
                _text(item) for item in self.features if _text(item)
            })),
        )
        # Narrative wording is deliberately excluded from identity. A renamed
        # story in the same test domain remains subject to its falsified history.
        identity = {
            "expected_sign": self.expected_sign,
            "universe_id": self.universe_id,
            "horizon": self.horizon,
            "regime": self.regime,
        }
        object.__setattr__(
            self, "hypothesis_id", f"HYP-{_digest(identity)[:24]}",
        )
        object.__setattr__(self, "content_hash", _digest(self._semantic_payload()))

    def _semantic_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hypothesis_id": self.hypothesis_id,
            "hypothesis_version": self.hypothesis_version,
            "mechanism": self.mechanism,
            "evidence_ids": list(self.evidence_ids),
            "data_snapshot_id": self.data_snapshot_id,
            "expected_sign": self.expected_sign,
            "universe_id": self.universe_id,
            "horizon": self.horizon,
            "regime": self.regime,
            "cost_model": dict(self.cost_model),
            "falsification_conditions": _conditions_payload(
                self.falsification_conditions,
            ),
            "invalidation_conditions": list(self.invalidation_conditions),
            "revision_of": self.revision_of,
            "revision_reason": self.revision_reason,
            "features": list(self.features),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self._semantic_payload(),
            "content_hash": self.content_hash,
            "status": self.status,
            "validation_errors": list(self.validation_errors),
            "ignored_fields": list(self.ignored_fields),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HypothesisSpec:
        """Whitelisted draft parsing; status, gates and approval are never read."""
        values = dict(payload)
        spec = cls(
            mechanism=_text(values.get("mechanism")),
            evidence_ids=tuple(
                _text(item) for item in values.get("evidence_ids") or []
            ),
            data_snapshot_id=_text(values.get("data_snapshot_id")),
            expected_sign=_text(values.get("expected_sign")),
            universe_id=_text(values.get("universe_id")),
            horizon=values.get("horizon") or 0,
            regime=_text(values.get("regime")),
            cost_model=dict(values.get("cost_model") or {}),
            falsification_conditions=tuple(
                dict(item)
                for item in values.get("falsification_conditions") or []
                if isinstance(item, Mapping)
            ),
            invalidation_conditions=tuple(
                _text(item) for item in values.get("invalidation_conditions") or []
            ),
            hypothesis_version=_text(values.get("hypothesis_version")),
            revision_of=_text(values.get("revision_of")) or None,
            revision_reason=_text(values.get("revision_reason")),
            features=tuple(_text(item) for item in values.get("features") or []),
        )
        ignored = tuple(sorted(set(values).difference(_KNOWN_FIELDS)))
        object.__setattr__(spec, "ignored_fields", ignored)
        return spec

    @classmethod
    def from_validated_dict(cls, payload: Mapping[str, Any]) -> HypothesisSpec:
        """Restore a trusted receipt only after checking its immutable identity."""
        if (
            payload.get("status") != "ready"
            or payload.get("validation_errors")
            or payload.get("schema_version") != HYPOTHESIS_SCHEMA_VERSION
        ):
            raise ValueError("hypothesis receipt is not ready")
        spec = cls.from_dict({
            key: value for key, value in payload.items() if key in _KNOWN_FIELDS
        })
        if (
            payload.get("hypothesis_id") != spec.hypothesis_id
            or payload.get("content_hash") != spec.content_hash
        ):
            raise ValueError("hypothesis receipt identity mismatch")
        return spec._validated(())

    def _validated(self, errors: Iterable[str]) -> HypothesisSpec:
        validated = HypothesisSpec(
            mechanism=self.mechanism,
            evidence_ids=self.evidence_ids,
            data_snapshot_id=self.data_snapshot_id,
            expected_sign=self.expected_sign,
            universe_id=self.universe_id,
            horizon=self.horizon,
            regime=self.regime,
            cost_model=self.cost_model,
            falsification_conditions=self.falsification_conditions,
            invalidation_conditions=self.invalidation_conditions,
            hypothesis_version=self.hypothesis_version,
            revision_of=self.revision_of,
            revision_reason=self.revision_reason,
            features=self.features,
        )
        object.__setattr__(validated, "ignored_fields", self.ignored_fields)
        normalized = tuple(dict.fromkeys(str(error) for error in errors))
        object.__setattr__(validated, "validation_errors", normalized)
        object.__setattr__(validated, "status", "draft" if normalized else "ready")
        return validated


@dataclass(frozen=True)
class HypothesisVerdict:
    """A deterministic result; ``not_falsified`` is not a promotion decision."""

    hypothesis_id: str
    hypothesis_version: str
    status: Literal["falsified", "not_falsified", "inconclusive"]
    matched_conditions: tuple[str, ...] = ()
    missing_metrics: tuple[str, ...] = ()
    observed_metrics: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "hypothesis_version": self.hypothesis_version,
            "status": self.status,
            "matched_conditions": list(self.matched_conditions),
            "missing_metrics": list(self.missing_metrics),
            "observed_metrics": dict(self.observed_metrics),
        }


def _metric(metrics: Mapping[str, Any], path: str) -> float | None:
    value: Any = metrics
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _compare(actual: float, operator: str, threshold: float) -> bool:
    return {
        "<": actual < threshold,
        "<=": actual <= threshold,
        ">": actual > threshold,
        ">=": actual >= threshold,
        "==": actual == threshold,
    }[operator]


def evaluate_falsification(
    spec: HypothesisSpec,
    metrics: Mapping[str, Any],
) -> HypothesisVerdict:
    """Evaluate predeclared direction and conditions without interpreting prose."""
    if spec.status != "ready":
        raise ValueError("only a ready hypothesis can be evaluated")
    matched: list[str] = []
    missing: list[str] = []
    observed: dict[str, float] = {}
    direction = _metric(metrics, "oos.ic_mean")
    if direction is None:
        direction = _metric(metrics, "final_holdout.ic_mean")
    if direction is None:
        missing.append("expected_sign")
    else:
        observed["expected_sign"] = direction
        if (
            (spec.expected_sign == "positive" and direction <= 0)
            or (spec.expected_sign == "negative" and direction >= 0)
        ):
            matched.append("expected_sign")

    for index, condition in enumerate(spec.falsification_conditions):
        path = str(condition["metric"])
        value = _metric(metrics, path)
        label = f"{index}:{path}"
        if value is None:
            missing.append(label)
            continue
        observed[path] = value
        if _compare(value, str(condition["operator"]), float(condition["threshold"])):
            matched.append(label)

    status: Literal["falsified", "not_falsified", "inconclusive"]
    if matched:
        status = "falsified"
    elif missing:
        status = "inconclusive"
    else:
        status = "not_falsified"
    return HypothesisVerdict(
        hypothesis_id=spec.hypothesis_id,
        hypothesis_version=spec.hypothesis_version,
        status=status,
        matched_conditions=tuple(matched),
        missing_metrics=tuple(missing),
        observed_metrics=observed,
    )


class HypothesisValidator:
    """Trusted validation context for untrusted, structured LLM drafts."""

    def __init__(
        self,
        *,
        evidence_store: EvidenceStore | None = None,
        as_of: str | None = None,
        evidence_snapshot: EvidenceBundle | Mapping[str, Any] | None = None,
        allowed_universes: Iterable[str] | None = None,
        allowed_regimes: Iterable[str] | None = None,
        allowed_features: Iterable[str] | None = None,
        allowed_data_snapshot_ids: Iterable[str] = (),
        global_ledger: GlobalResearchLedger | None = None,
        prior_evaluations: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        self.evidence_store = evidence_store
        self.as_of = as_of
        self.evidence_snapshot = evidence_snapshot
        self.allowed_universes = (
            None if allowed_universes is None else frozenset(allowed_universes)
        )
        self.allowed_regimes = (
            None if allowed_regimes is None else frozenset(allowed_regimes)
        )
        self.allowed_features = (
            None if allowed_features is None else frozenset(allowed_features)
        )
        self.allowed_data_snapshot_ids = frozenset(allowed_data_snapshot_ids)
        self.global_ledger = global_ledger
        self.prior_evaluations = tuple(dict(item) for item in prior_evaluations)
        self._snapshot_cache: EvidenceBundle | Mapping[str, Any] | None = None

    def _snapshot(self) -> EvidenceBundle | Mapping[str, Any] | None:
        if self.evidence_snapshot is not None:
            return self.evidence_snapshot
        if self._snapshot_cache is not None:
            return self._snapshot_cache
        if self.evidence_store is not None:
            self._snapshot_cache = self.evidence_store.create_snapshot(
                as_of=self.as_of or "",
            )
        return self._snapshot_cache

    @staticmethod
    def _snapshot_value(snapshot: Any, field: str) -> Any:
        if isinstance(snapshot, Mapping):
            return snapshot.get(field)
        return getattr(snapshot, field)

    def _validate_evidence(self, spec: HypothesisSpec, errors: list[str]) -> None:
        if not spec.evidence_ids and not spec.data_snapshot_id:
            errors.append("evidence_or_snapshot_required")
            return
        snapshot = self._snapshot()
        snapshot_id = (
            _text(self._snapshot_value(snapshot, "evidence_snapshot_id"))
            if snapshot is not None else ""
        )
        if spec.data_snapshot_id:
            if snapshot is not None and spec.data_snapshot_id != snapshot_id:
                errors.append("data_snapshot_mismatch")
            elif (
                snapshot is None
                and spec.data_snapshot_id not in self.allowed_data_snapshot_ids
            ):
                errors.append("data_snapshot_not_verified")
        if not spec.evidence_ids:
            return
        if snapshot is None:
            errors.append("evidence_pit_context_required")
            return
        visible = frozenset(
            str(item) for item in self._snapshot_value(snapshot, "document_ids")
        )
        errors.extend(
            f"evidence_not_visible:{evidence_id}"
            for evidence_id in spec.evidence_ids
            if evidence_id not in visible
        )

    def _validate_expression(
        self,
        spec: HypothesisSpec,
        expression: str | None,
        errors: list[str],
    ) -> None:
        if expression is None:
            return
        from quant.factors.mining.canonical import (
            CanonicalizationError,
            normalize_expression,
        )
        from quant.services.advanced_mining.expression_tree import NodeType

        try:
            normalized = normalize_expression(expression)
        except (CanonicalizationError, ValueError, SyntaxError, RecursionError):
            errors.append("expression_invalid")
            return
        features: set[str] = set()
        stack = [normalized.node]
        while stack:
            node = stack.pop()
            if node.node_type == NodeType.FEATURE:
                features.add(str(node.value))
            stack.extend(node.children)
        if spec.features and set(spec.features) != features:
            errors.append("features_do_not_match_expression")
        if self.allowed_features is not None:
            errors.extend(
                f"expression_feature_not_allowed:{feature}"
                for feature in sorted(features.difference(self.allowed_features))
            )

    def _prior_evaluations(self, hypothesis_id: str) -> list[dict[str, Any]]:
        rows = [
            dict(item) for item in self.prior_evaluations
            if item.get("hypothesis_id") == hypothesis_id
        ]
        if self.global_ledger is not None:
            rows.extend(
                self.global_ledger.list_evaluations(hypothesis_id=hypothesis_id),
            )
        return rows

    @staticmethod
    def _materially_revised(
        spec: HypothesisSpec,
        previous: Mapping[str, Any] | None,
    ) -> bool:
        if previous is None or not isinstance(previous.get("hypothesis_spec"), Mapping):
            return False
        old = HypothesisSpec.from_dict(previous["hypothesis_spec"])
        return any((
            spec.evidence_ids != old.evidence_ids,
            spec.data_snapshot_id != old.data_snapshot_id,
            _conditions_payload(spec.falsification_conditions)
            != _conditions_payload(old.falsification_conditions),
            spec.invalidation_conditions != old.invalidation_conditions,
        ))

    def _validate_resubmission(self, spec: HypothesisSpec, errors: list[str]) -> None:
        falsified = [
            row for row in self._prior_evaluations(spec.hypothesis_id)
            if row.get("status") == "falsified"
            or "falsified" in (row.get("statuses") or [])
        ]
        if not falsified:
            return
        if any(
            row.get("hypothesis_version") == spec.hypothesis_version
            for row in falsified
        ):
            errors.append(
                f"falsified_hypothesis_version:{spec.hypothesis_version}",
            )
            return
        latest = max(
            falsified,
            key=lambda row: int(
                str(row.get("hypothesis_version") or "v0").removeprefix("v"),
            ),
        )
        previous = (
            latest
            if latest.get("hypothesis_version") == spec.revision_of else None
        )
        if previous is None:
            errors.append("revision_of_required")
        if not spec.revision_reason:
            errors.append("revision_reason_required")
        if not self._materially_revised(spec, previous):
            errors.append("revision_material_change_required")

    @staticmethod
    def _validate_required_fields(
        candidate: HypothesisSpec,
        errors: list[str],
    ) -> None:
        errors.extend(
            f"{field_name}_required"
            for field_name in (
                "mechanism", "expected_sign", "universe_id", "regime",
                "hypothesis_version",
            )
            if not getattr(candidate, field_name)
        )
        if candidate.expected_sign and candidate.expected_sign not in _EXPECTED_SIGNS:
            errors.append("expected_sign_invalid")
        if type(candidate.horizon) is not int or not 1 <= candidate.horizon <= 252:
            errors.append("horizon_invalid")
        if candidate.hypothesis_version and not _VERSION_RE.fullmatch(
            candidate.hypothesis_version,
        ):
            errors.append("hypothesis_version_invalid")
        if candidate.revision_of and not _VERSION_RE.fullmatch(
            candidate.revision_of,
        ):
            errors.append("revision_of_invalid")
        if not candidate.falsification_conditions:
            errors.append("falsification_conditions_required")
        if not candidate.invalidation_conditions:
            errors.append("invalidation_conditions_required")

    @staticmethod
    def _validate_cost_and_conditions(
        candidate: HypothesisSpec,
        errors: list[str],
    ) -> None:
        if not candidate.cost_model:
            errors.append("cost_model_required")
        elif (
            not {"commission_bps", "slippage_bps"}.issubset(candidate.cost_model)
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0
                for value in candidate.cost_model.values()
            )
        ):
            errors.append("cost_model_invalid")
        for index, condition in enumerate(candidate.falsification_conditions):
            threshold = condition.get("threshold")
            if (
                condition.get("metric") not in _CONDITION_METRICS
                or condition.get("operator") not in _CONDITION_OPERATORS
                or isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(float(threshold))
            ):
                errors.append(f"falsification_condition_invalid:{index}")

    def validate(
        self,
        spec: HypothesisSpec | Mapping[str, Any],
        *,
        expression: str | None = None,
    ) -> HypothesisSpec:
        """Return a draft with errors or a ready spec; never mutate gate settings."""
        candidate = (
            spec if isinstance(spec, HypothesisSpec)
            else HypothesisSpec.from_dict(spec)
        )
        errors: list[str] = []
        self._validate_required_fields(candidate, errors)
        self._validate_cost_and_conditions(candidate, errors)
        if (
            self.allowed_universes is not None
            and candidate.universe_id
            and candidate.universe_id not in self.allowed_universes
        ):
            errors.append("universe_not_allowed")
        if (
            self.allowed_regimes is not None
            and candidate.regime
            and candidate.regime not in self.allowed_regimes
        ):
            errors.append("regime_not_allowed")
        self._validate_evidence(candidate, errors)
        self._validate_expression(candidate, expression, errors)
        self._validate_resubmission(candidate, errors)
        return candidate._validated(errors)


__all__ = [
    "HYPOTHESIS_SCHEMA_VERSION",
    "HypothesisSpec",
    "HypothesisValidator",
    "HypothesisVerdict",
    "evaluate_falsification",
]
