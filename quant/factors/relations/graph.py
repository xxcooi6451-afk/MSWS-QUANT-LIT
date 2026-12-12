"""Deterministic factor graph with explicit, non-causal edge semantics."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from quant.factors.mining.gp_v2.statistics.multiple_testing import correct_pvalues

if TYPE_CHECKING:
    from quant.factors.mining.canonical import FactorCandidate

_RELATION_TYPES = {
    "lineage",
    "statistical",
    "conditional",
    "combination",
    "economic_hypothesis",
}


@dataclass(frozen=True)
class FactorNode:
    factor_id: str
    expression: str
    hypothesis: str = ""
    hypothesis_id: str | None = None
    hypothesis_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "expression": self.expression,
            "hypothesis": self.hypothesis,
            "hypothesis_id": self.hypothesis_id,
            "hypothesis_version": self.hypothesis_version,
        }


@dataclass(frozen=True)
class RelationEdge:
    source_id: str
    target_id: str
    relation_type: str
    method: str
    window: int
    effect_size: float
    sample_count: int
    evidence_snapshot_id: str
    regime: str = "all"
    stability: tuple[float, ...] = ()
    p_value: float = 1.0
    fdr_q: float = 1.0
    causal_claim: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    hypothesis_id: str | None = None
    hypothesis_version: str | None = None
    edge_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.source_id or not self.target_id or self.source_id == self.target_id:
            raise ValueError("relation endpoints must be distinct and non-empty")
        if self.relation_type not in _RELATION_TYPES:
            raise ValueError(f"unknown relation type: {self.relation_type}")
        if not self.method or not self.regime:
            raise ValueError("method and regime must be non-empty")
        if not self.evidence_snapshot_id.strip():
            raise ValueError("evidence_snapshot_id is required")
        if (
            isinstance(self.window, bool)
            or not isinstance(self.window, int)
            or self.window < 0
        ):
            raise ValueError("window must be a non-negative integer")
        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count < 0
        ):
            raise ValueError("sample_count must be a non-negative integer")
        if not math.isfinite(self.effect_size):
            raise ValueError("effect_size must be finite")
        if any(not math.isfinite(value) for value in self.stability):
            raise ValueError("stability values must be finite")
        if not 0.0 <= self.p_value <= 1.0 or not 0.0 <= self.fdr_q <= 1.0:
            raise ValueError("p_value and fdr_q must be probabilities")
        if self.causal_claim:
            raise ValueError("production relation edges cannot make causal claims")
        object.__setattr__(self, "metadata", dict(self.metadata))
        identity = json.dumps(
            [
                "factor-relation-v1",
                self.source_id,
                self.target_id,
                self.relation_type,
                self.method,
                self.window,
                self.regime,
                self.evidence_snapshot_id,
                self.hypothesis_id,
                self.hypothesis_version,
            ],
            ensure_ascii=True,
            separators=(",", ":"),
        )
        object.__setattr__(
            self, "edge_id", hashlib.sha256(identity.encode("ascii")).hexdigest()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "method": self.method,
            "window": self.window,
            "regime": self.regime,
            "effect_size": self.effect_size,
            "stability": list(self.stability),
            "p_value": self.p_value,
            "fdr_q": self.fdr_q,
            "sample_count": self.sample_count,
            "evidence_snapshot_id": self.evidence_snapshot_id,
            "causal_claim": False,
            "metadata": dict(self.metadata),
            "hypothesis_id": self.hypothesis_id,
            "hypothesis_version": self.hypothesis_version,
        }


@dataclass
class FactorRelationGraph:
    evidence_snapshot_id: str
    _nodes: dict[str, FactorNode] = field(default_factory=dict, init=False)
    _edges: dict[str, RelationEdge] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not self.evidence_snapshot_id.strip():
            raise ValueError("evidence_snapshot_id is required")

    @property
    def nodes(self) -> tuple[FactorNode, ...]:
        return tuple(self._nodes.values())

    @property
    def edges(self) -> tuple[RelationEdge, ...]:
        return tuple(self._edges.values())

    def register(self, candidate: FactorCandidate) -> None:
        existing = self._nodes.get(candidate.ast_hash)
        if existing is not None and (
            existing.expression != candidate.canonical
            or existing.hypothesis_id != candidate.hypothesis_id
            or existing.hypothesis_version != candidate.hypothesis_version
        ):
            raise ValueError(f"factor identity conflict: {candidate.ast_hash}")
        self._nodes[candidate.ast_hash] = FactorNode(
            factor_id=candidate.ast_hash,
            expression=candidate.canonical,
            hypothesis=candidate.hypothesis,
            hypothesis_id=candidate.hypothesis_id,
            hypothesis_version=candidate.hypothesis_version,
        )

    def add_edge(self, edge: RelationEdge) -> bool:
        if edge.evidence_snapshot_id != self.evidence_snapshot_id:
            raise ValueError("edge evidence snapshot does not match the graph")
        if edge.source_id not in self._nodes or edge.target_id not in self._nodes:
            raise ValueError("relation endpoints must be registered factors")
        source = self._nodes[edge.source_id]
        target = self._nodes[edge.target_id]
        shared_identity = (
            source.hypothesis_id is not None
            and (source.hypothesis_id, source.hypothesis_version)
            == (target.hypothesis_id, target.hypothesis_version)
        )
        if shared_identity and edge.hypothesis_id is None:
            edge = replace(
                edge,
                hypothesis_id=source.hypothesis_id,
                hypothesis_version=source.hypothesis_version,
            )
        elif shared_identity and (
            edge.hypothesis_id != source.hypothesis_id
            or edge.hypothesis_version != source.hypothesis_version
        ):
            raise ValueError("relation edge hypothesis identity does not match nodes")
        existing = self._edges.get(edge.edge_id)
        if existing is not None:
            if existing != edge:
                raise ValueError(f"relation edge conflict: {edge.edge_id}")
            return False
        self._edges[edge.edge_id] = edge
        return True

    def add_lineage(self, candidate: FactorCandidate) -> list[RelationEdge]:
        if candidate.ast_hash not in self._nodes:
            raise ValueError("candidate must be registered before adding lineage")
        created = []
        for parent_id in candidate.parent_ids:
            edge = RelationEdge(
                source_id=parent_id,
                target_id=candidate.ast_hash,
                relation_type="lineage",
                method=candidate.operator,
                window=0,
                effect_size=0.0,
                sample_count=0,
                evidence_snapshot_id=self.evidence_snapshot_id,
                metadata={"hypothesis": candidate.hypothesis},
                hypothesis_id=candidate.hypothesis_id,
                hypothesis_version=candidate.hypothesis_version,
            )
            if self.add_edge(edge):
                created.append(edge)
        return created

    def apply_fdr(self) -> None:
        families: dict[tuple[object, ...], list[RelationEdge]] = {}
        for edge in self.edges:
            if edge.relation_type == "lineage":
                continue
            key = (
                edge.relation_type,
                edge.method,
                edge.window,
                edge.regime,
                edge.evidence_snapshot_id,
            )
            families.setdefault(key, []).append(edge)
        for edges in families.values():
            adjusted = correct_pvalues(
                np.asarray([edge.p_value for edge in edges]), method="bh_fdr"
            )
            for edge, q_value in zip(edges, adjusted, strict=True):
                self._edges[edge.edge_id] = replace(
                    edge, fdr_q=float(q_value)
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_snapshot_id": self.evidence_snapshot_id,
            "causal_claim": False,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
        }


__all__ = ["FactorNode", "FactorRelationGraph", "RelationEdge"]
