"""Structured, falsifiable economic hypothesis contracts (Task 8D)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from quant.common.reproducibility import TrialLedger
from quant.evidence import EvidenceDocument, EvidenceStore
from quant.factors.mining.canonical import CandidateQueue, build_candidate
from quant.factors.mining.research_runner import _candidate_id
from quant.factors.relations.graph import FactorRelationGraph
from quant.research.global_ledger import GlobalResearchLedger
from quant.research.hypothesis import (
    HYPOTHESIS_SCHEMA_VERSION,
    HypothesisSpec,
    HypothesisValidator,
    evaluate_falsification,
)
from quant.services.advanced_mining.llm_proposer import (
    FactorProposal,
    ProposalConfig,
    parse_proposals,
    validate_proposal,
)


def _document(**overrides) -> EvidenceDocument:
    values = {
        "document_id": "doc-visible",
        "source": "cninfo",
        "source_document_id": "announcement-1",
        "source_url": "https://example.test/announcement-1",
        "title": "Quarterly report",
        "raw_content_uri": "evidence/raw/announcement-1.pdf",
        "content_hash": "c" * 64,
        "published_at": "2026-01-10T09:00:00+08:00",
        "first_seen_at": "2026-01-10T09:05:00+08:00",
        "available_at": "2026-01-10T09:05:00+08:00",
        "ingested_at": "2026-01-10T09:06:00+08:00",
        "entities": ("600519",),
        "symbols": ("600519",),
        "parser_version": "1.0.0",
        "license": "public-announcement",
        "source_authority": "official",
    }
    values.update(overrides)
    return EvidenceDocument(**values)


def _payload(**overrides) -> dict:
    payload = {
        "mechanism": "Volume confirmation improves price continuation",
        "evidence_ids": ["doc-visible"],
        "data_snapshot_id": "",
        "expected_sign": "positive",
        "universe_id": "csi300",
        "horizon": 5,
        "regime": "high_liquidity",
        "cost_model": {"commission_bps": 3.0, "slippage_bps": 5.0},
        "falsification_conditions": [
            {"metric": "oos.ic_mean", "operator": "<=", "threshold": 0.0},
        ],
        "invalidation_conditions": ["liquidity regime changes"],
        "hypothesis_version": "v1",
    }
    payload.update(overrides)
    return payload


def _validator(store: EvidenceStore, **kwargs) -> HypothesisValidator:
    return HypothesisValidator(
        evidence_store=store,
        as_of="2026-01-12T00:00:00+00:00",
        allowed_universes={"csi300"},
        allowed_regimes={"high_liquidity"},
        **kwargs,
    )


@pytest.fixture
def evidence_store(tmp_path: Path):
    store = EvidenceStore(tmp_path / "hypothesis-evidence.db")
    assert store.ingest(_document()).status == "stored"
    return store


def test_complete_spec_is_ready_versioned_and_deterministic(evidence_store):
    draft = HypothesisSpec.from_dict(_payload())
    validated = _validator(evidence_store).validate(draft)

    assert draft.status == "draft"
    assert validated.status == "ready"
    assert validated.hypothesis_id.startswith("HYP-")
    assert validated.schema_version == HYPOTHESIS_SCHEMA_VERSION
    assert validated.hypothesis_version == "v1"
    assert validated.to_dict()["evidence_ids"] == ["doc-visible"]
    assert validated.content_hash == HypothesisSpec.from_dict(
        _payload(),
    ).content_hash

    revised = HypothesisSpec.from_dict(_payload(hypothesis_version="v2"))
    assert revised.hypothesis_id == validated.hypothesis_id
    assert revised.content_hash != validated.content_hash


@pytest.mark.parametrize(
    "field",
    (
        "mechanism",
        "expected_sign",
        "universe_id",
        "horizon",
        "regime",
        "cost_model",
        "falsification_conditions",
        "invalidation_conditions",
        "hypothesis_version",
    ),
)
def test_missing_required_fields_cannot_become_ready(field, evidence_store):
    payload = _payload()
    payload[field] = [] if field.endswith("conditions") else ""

    validated = _validator(evidence_store).validate(
        HypothesisSpec.from_dict(payload),
    )

    assert validated.status == "draft"
    assert any(field in error for error in validated.validation_errors)
    with pytest.raises(ValueError, match="ready"):
        evaluate_falsification(validated, {"oos": {"ic_mean": 0.2}})


def test_evidence_or_snapshot_is_required(evidence_store):
    spec = HypothesisSpec.from_dict(_payload(evidence_ids=[], data_snapshot_id=""))

    validated = _validator(evidence_store).validate(spec)

    assert validated.status == "draft"
    assert "evidence_or_snapshot_required" in validated.validation_errors


def test_evidence_pit_visibility_is_enforced(tmp_path):
    store = EvidenceStore(tmp_path / "pit-evidence.db")
    assert store.ingest(_document(
        document_id="doc-late",
        source_document_id="late-announcement",
        published_at="2026-01-13T09:00:00+08:00",
        first_seen_at="2026-01-13T09:05:00+08:00",
        available_at="2026-01-13T09:05:00+08:00",
        ingested_at="2026-01-13T09:06:00+08:00",
    )).status == "stored"
    spec = HypothesisSpec.from_dict(_payload(
        evidence_ids=["doc-late"],
        data_snapshot_id="",
    ))

    early = HypothesisValidator(
        evidence_store=store,
        as_of="2026-01-12T00:00:00+00:00",
    ).validate(spec)
    late = HypothesisValidator(
        evidence_store=store,
        as_of="2026-01-14T00:00:00+00:00",
    ).validate(spec)

    assert early.status == "draft"
    assert "evidence_not_visible:doc-late" in early.validation_errors
    assert late.status == "ready"


def test_untrusted_payload_cannot_override_schema_gates_or_approval(evidence_store):
    raw = json.dumps({
        "proposals": [{
            "expression": "ts_rank(volume, 20)",
            "rationale": "untrusted explanation",
            "hypothesis": _payload(
                schema_version="attacker-controlled",
                status="ready",
                approved=True,
                promotion_status="active",
                min_oos_icir=-1000,
                fdr_rejected=True,
            ),
        }],
    })

    proposal = parse_proposals(raw)[0]
    validated = validate_proposal(
        proposal,
        ProposalConfig(),
        hypothesis_validator=_validator(evidence_store),
    )
    payload = validated.to_dict()

    assert validated.accepted
    assert validated.hypothesis_spec is not None
    assert validated.hypothesis_spec.schema_version == HYPOTHESIS_SCHEMA_VERSION
    assert validated.hypothesis_spec.status == "ready"
    assert "approved" in validated.hypothesis_spec.ignored_fields
    assert "promotion_status" in validated.hypothesis_spec.ignored_fields
    assert "promotion_status" not in payload
    assert "approved" not in payload["hypothesis_spec"]
    assert "min_oos_icir" not in payload["hypothesis_spec"]
    assert "fdr_rejected" not in payload["hypothesis_spec"]


def test_invalid_domains_and_direction_fail_closed(evidence_store):
    spec = HypothesisSpec.from_dict(_payload(
        expected_sign="bullish",
        horizon=0,
        universe_id="unknown-universe",
        regime="unknown-regime",
        cost_model={"commission_bps": -1, "slippage_bps": 5},
    ))

    validated = _validator(evidence_store).validate(spec)

    assert validated.status == "draft"
    assert "expected_sign_invalid" in validated.validation_errors
    assert "horizon_invalid" in validated.validation_errors
    assert "universe_not_allowed" in validated.validation_errors
    assert "regime_not_allowed" in validated.validation_errors
    assert "cost_model_invalid" in validated.validation_errors


def test_incomplete_llm_hypothesis_is_not_evaluated(evidence_store):
    proposal = FactorProposal(
        "ts_rank(volume, 20)",
        hypothesis_spec=HypothesisSpec.from_dict(_payload(expected_sign="")),
    )

    validated = validate_proposal(
        proposal,
        ProposalConfig(),
        hypothesis_validator=_validator(evidence_store),
    )

    assert not validated.accepted
    assert "hypothesis_draft" in (validated.error or "")
    assert "expected_sign" in (validated.error or "")


def test_candidate_and_lineage_edge_share_structured_identity(evidence_store):
    spec = _validator(evidence_store).validate(
        HypothesisSpec.from_dict(_payload()),
    )
    parent = build_candidate("ts_mean(close, 5)", hypothesis_spec=spec)
    child = build_candidate(
        "ts_mean(close, 10)",
        parent_ids=(parent.ast_hash,),
        hypothesis_spec=spec,
    )
    graph = FactorRelationGraph("EVS-test")
    graph.register(parent)
    graph.register(child)

    edge = graph.add_lineage(child)[0]

    assert child.hypothesis_id == spec.hypothesis_id
    assert child.hypothesis_version == "v1"
    assert child.to_dict()["hypothesis_spec"]["status"] == "ready"
    assert edge.hypothesis_id == spec.hypothesis_id
    assert edge.hypothesis_version == "v1"
    assert graph.nodes[0].hypothesis_id == spec.hypothesis_id


def test_falsification_is_replayed_and_blocks_relabelled_resubmission(
    evidence_store,
    tmp_path,
):
    spec = _validator(evidence_store).validate(
        HypothesisSpec.from_dict(_payload()),
    )
    ledger = GlobalResearchLedger(tmp_path / "hypothesis-ledger.db")
    stored = ledger.record_hypothesis_outcome(
        spec,
        metrics={"oos": {"ic_mean": -0.02, "icir": -0.4, "n_periods": 40}},
        expression="ts_rank(volume, 20)",
        canonical="(ts_rank volume 20)",
        ast_hash="ast-volume-rank-20",
        parameters={},
        trial_family="volume-confirmation",
        run_id="falsified-run",
        source="gp",
        data_fingerprint="panel-2026",
        code_version={"commit": "test"},
        evidence_snapshot_id="EVS-test",
    )

    assert stored["status"] == "falsified"
    assert stored["hypothesis_id"] == spec.hypothesis_id
    assert stored["family_declaration"]["hypothesis_id"] == spec.hypothesis_id
    assert stored["metrics"]["hypothesis_verdict"]["status"] == "falsified"
    blocked = _validator(
        evidence_store,
        global_ledger=ledger,
    ).validate(HypothesisSpec.from_dict(_payload()))

    assert blocked.status == "draft"
    assert "falsified_hypothesis_version:v1" in blocked.validation_errors
    relabelled = _validator(
        evidence_store,
        global_ledger=ledger,
    ).validate(
        HypothesisSpec.from_dict(_payload(
            mechanism="A completely renamed economic story",
        )),
        expression="ts_mean(close, 10)",
    )
    assert relabelled.hypothesis_id == spec.hypothesis_id
    assert relabelled.status == "draft"
    assert "falsified_hypothesis_version:v1" in relabelled.validation_errors
    ledger.close()


def test_revision_requires_reason_and_new_evidence_or_conditions(evidence_store):
    prior = [{
        "hypothesis_id": HypothesisSpec.from_dict(_payload()).hypothesis_id,
        "hypothesis_version": "v1",
        "status": "falsified",
        "hypothesis_spec": _payload(),
    }]
    validator = HypothesisValidator(
        evidence_store=evidence_store,
        as_of="2026-01-12T00:00:00+00:00",
        prior_evaluations=prior,
    )
    unconditional = HypothesisSpec.from_dict(_payload(hypothesis_version="v2"))
    reason_only = HypothesisSpec.from_dict(_payload(
        hypothesis_version="v2",
        revision_of="v1",
        revision_reason="new evidence reviewed",
    ))
    revised = HypothesisSpec.from_dict(_payload(
        hypothesis_version="v2",
        revision_of="v1",
        revision_reason="new evidence reviewed",
        falsification_conditions=[{
            "metric": "oos.ic_mean",
            "operator": "<",
            "threshold": -0.01,
        }],
    ))

    assert "revision_reason_required" in validator.validate(
        unconditional,
    ).validation_errors
    assert "revision_material_change_required" in validator.validate(
        reason_only,
    ).validation_errors
    assert validator.validate(revised).status == "ready"


def test_expected_sign_and_conditions_have_deterministic_verdicts(evidence_store):
    spec = _validator(evidence_store).validate(
        HypothesisSpec.from_dict(_payload()),
    )

    supported = evaluate_falsification(
        spec,
        {"oos": {"ic_mean": 0.03, "icir": 0.5, "n_periods": 40}},
    )
    falsified = evaluate_falsification(
        spec,
        {"oos": {"ic_mean": -0.03, "icir": -0.5, "n_periods": 40}},
    )
    inconclusive = evaluate_falsification(spec, {"oos": {}})

    assert supported.status == "not_falsified"
    assert falsified.status == "falsified"
    assert "expected_sign" in falsified.matched_conditions
    assert inconclusive.status == "inconclusive"


def test_ready_spec_is_immutable_and_receipt_tampering_fails(evidence_store):
    spec = _validator(evidence_store).validate(
        HypothesisSpec.from_dict(_payload()),
    )

    with pytest.raises(TypeError):
        spec.cost_model["commission_bps"] = 0
    with pytest.raises(TypeError):
        spec.falsification_conditions[0]["threshold"] = 999

    tampered = spec.to_dict()
    tampered["falsification_conditions"][0]["threshold"] = 999
    with pytest.raises(ValueError, match="identity mismatch"):
        HypothesisSpec.from_validated_dict(tampered)


def test_candidate_queue_never_evaluates_a_draft():
    class Evaluator:
        def __init__(self):
            self.calls = []

        def evaluate_expression(self, expression):
            self.calls.append(expression)
            return expression

    evaluator = Evaluator()
    queue = CandidateQueue(evaluator=evaluator)
    assert queue.add(
        "close",
        hypothesis_spec=HypothesisSpec.from_dict(_payload(expected_sign="")),
    ) is not None

    with pytest.raises(ValueError, match="ready"):
        queue.evaluate()
    assert evaluator.calls == []


def test_structured_context_cannot_fallback_to_legacy_templates(evidence_store):
    from quant.services.advanced_mining.llm_proposer import FactorProposer

    def unavailable(_messages):
        raise RuntimeError("offline")

    proposals = FactorProposer(
        ProposalConfig(n_candidates=2, allow_fallback=True),
        llm_call=unavailable,
        hypothesis_validator=_validator(evidence_store),
    ).propose()

    assert proposals
    assert all(not proposal.accepted for proposal in proposals)
    assert all(
        proposal.error == "structured_hypothesis_required"
        for proposal in proposals
    )


def test_revision_must_extend_the_latest_falsified_version(evidence_store):
    original = HypothesisSpec.from_dict(_payload())
    prior = [
        {
            "hypothesis_id": original.hypothesis_id,
            "hypothesis_version": version,
            "status": "falsified",
            "hypothesis_spec": _payload(hypothesis_version=version),
        }
        for version in ("v1", "v2")
    ]
    validator = HypothesisValidator(
        evidence_store=evidence_store,
        as_of="2026-01-12T00:00:00+00:00",
        prior_evaluations=prior,
    )
    stale_revision = HypothesisSpec.from_dict(_payload(
        hypothesis_version="v3",
        revision_of="v1",
        revision_reason="new evidence reviewed",
        falsification_conditions=[{
            "metric": "oos.ic_mean",
            "operator": "<",
            "threshold": -0.01,
        }],
    ))

    validated = validator.validate(stale_revision)

    assert validated.status == "draft"
    assert "revision_of_required" in validated.validation_errors


def test_local_candidate_identity_includes_hypothesis_version():
    base = {"method": "gp", "expression": "close", "parameters": {}}
    first = _candidate_id({
        **base,
        "hypothesis_id": "HYP-shared",
        "hypothesis_version": "v1",
    })
    revised = _candidate_id({
        **base,
        "hypothesis_id": "HYP-shared",
        "hypothesis_version": "v2",
    })

    assert first != revised
    assert _candidate_id(base) == _candidate_id(base)


def test_trial_ledger_rejects_same_version_with_different_content(evidence_store):
    spec = _validator(evidence_store).validate(
        HypothesisSpec.from_dict(_payload()),
    )
    changed = _validator(evidence_store).validate(
        HypothesisSpec.from_dict(_payload(mechanism="Same version, new story")),
    )
    ledger = TrialLedger("structured")
    ledger.record(
        "close",
        canonical="close",
        ast_hash="ast-close",
        hypothesis_id=spec.hypothesis_id,
        hypothesis_version=spec.hypothesis_version,
        hypothesis_spec=spec.to_dict(),
    )

    with pytest.raises(ValueError, match="content conflict"):
        ledger.record(
            "close",
            canonical="close",
            ast_hash="ast-close",
            hypothesis_id=changed.hypothesis_id,
            hypothesis_version=changed.hypothesis_version,
            hypothesis_spec=changed.to_dict(),
        )
