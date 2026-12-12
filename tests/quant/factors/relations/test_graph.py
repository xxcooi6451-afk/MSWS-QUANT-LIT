from __future__ import annotations

import pytest

from quant.factors.mining.canonical import build_candidate
from quant.factors.relations.graph import (
    FactorRelationGraph,
    RelationEdge,
)


def _candidates():
    parent = build_candidate("ts_mean(close, 5)", source="manual")
    other = build_candidate("ts_rank(volume, 5)", source="manual")
    child = build_candidate(
        "cs_rank(ts_mean(close, 5))",
        source="mutation",
        parent_ids=(parent.ast_hash,),
        hypothesis="cross-sectional confirmation",
        operator="cross_section",
    )
    return parent, other, child


def _edge(source: str, target: str, p_value: float, method: str):
    return RelationEdge(
        source_id=source,
        target_id=target,
        relation_type="statistical",
        method=method,
        window=20,
        effect_size=0.2,
        p_value=p_value,
        sample_count=20,
        evidence_snapshot_id="EVS-test",
    )


def test_lineage_uses_candidate_parents_and_complete_evidence():
    parent, _, child = _candidates()
    graph = FactorRelationGraph("EVS-test")
    graph.register(parent)
    graph.register(child)

    created = graph.add_lineage(child)
    created_again = graph.add_lineage(child)

    assert len(created) == 1
    assert created_again == []
    edge = created[0]
    assert edge.source_id == parent.ast_hash
    assert edge.target_id == child.ast_hash
    assert edge.relation_type == "lineage"
    assert edge.method == "cross_section"
    assert edge.window == 0
    assert edge.evidence_snapshot_id == "EVS-test"
    assert edge.causal_claim is False
    assert edge.edge_id == graph.edges[0].edge_id
    assert graph.to_dict()["edges"][0]["fdr_q"] == 1.0


def test_fdr_is_adjusted_within_each_method_family():
    parent, other, child = _candidates()
    graph = FactorRelationGraph("EVS-test")
    for candidate in (parent, other, child):
        graph.register(candidate)
    graph.add_edge(_edge(parent.ast_hash, child.ast_hash, 0.005, "pearson"))
    graph.add_edge(_edge(parent.ast_hash, other.ast_hash, 0.02, "pearson"))
    graph.add_edge(_edge(child.ast_hash, other.ast_hash, 0.03, "pearson"))
    graph.add_edge(
        _edge(other.ast_hash, child.ast_hash, 0.001, "mutual_information")
    )

    graph.apply_fdr()

    by_method = {}
    for edge in graph.edges:
        by_method.setdefault(edge.method, []).append(edge.fdr_q)
    assert by_method["pearson"] == pytest.approx([0.015, 0.03, 0.03])
    assert by_method["mutual_information"] == pytest.approx([0.001])


def test_production_edges_cannot_claim_causality():
    parent, _, child = _candidates()

    with pytest.raises(ValueError, match="causal"):
        RelationEdge(
            source_id=parent.ast_hash,
            target_id=child.ast_hash,
            relation_type="statistical",
            method="experimental_granger",
            window=20,
            effect_size=0.5,
            sample_count=20,
            evidence_snapshot_id="EVS-test",
            causal_claim=True,
        )


@pytest.mark.parametrize(
    "overrides",
    (
        {"evidence_snapshot_id": ""},
        {"p_value": 1.1},
        {"fdr_q": -0.1},
        {"sample_count": -1},
        {"window": -1},
    ),
)
def test_edge_validation_fails_closed(overrides):
    parent, _, child = _candidates()
    values = {
        "source_id": parent.ast_hash,
        "target_id": child.ast_hash,
        "relation_type": "statistical",
        "method": "pearson",
        "window": 20,
        "effect_size": 0.2,
        "p_value": 0.05,
        "fdr_q": 1.0,
        "sample_count": 20,
        "evidence_snapshot_id": "EVS-test",
    }
    values.update(overrides)

    with pytest.raises(ValueError):
        RelationEdge(**values)
