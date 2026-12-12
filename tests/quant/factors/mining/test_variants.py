from __future__ import annotations

import pytest

from quant.factors.mining.canonical import CanonicalizationError, build_candidate
from quant.factors.mining.variants import FactorMutator, VariantConfig
from quant.services.advanced_mining.llm_proposer import (
    FactorProposal,
    ProposalConfig,
    validate_proposal,
)


def _parent():
    return build_candidate(
        "ts_mean(close, 5)",
        source="manual",
        hypothesis="short-term trend",
    )


def test_window_mutation_preserves_parent_and_parameters():
    parent = _parent()
    child = FactorMutator().mutate_window(parent, 10)

    assert child.canonical == "ts_mean(close, n=10)"
    assert child.parent_ids == (parent.ast_hash,)
    assert child.operator == "window"
    assert child.parameters == {"from": 5, "to": 10}
    assert child.hypothesis


def test_time_series_cross_section_and_nonlinear_mutations():
    parent = _parent()
    mutator = FactorMutator()

    temporal = mutator.mutate_time_series(parent, "ts_delta", 5)
    cross_section = mutator.mutate_cross_section(parent, "cs_rank")
    nonlinear = mutator.mutate_nonlinear(parent, "ts_sqrt")

    assert temporal.canonical == "ts_delta(ts_mean(close, n=5), n=5)"
    assert cross_section.canonical == "cs_rank(ts_mean(close, n=5))"
    assert nonlinear.canonical == "ts_sqrt(ts_abs(ts_mean(close, n=5)))"


def test_conditional_and_combination_mutations_have_complete_lineage():
    parent = _parent()
    other = build_candidate("ts_rank(volume, 5)", source="manual")
    mutator = FactorMutator()

    conditional = mutator.mutate_conditional(parent, "ts_delta(close, 5)")
    combined = mutator.combine(parent, other, "+")

    assert conditional.canonical == (
        "where(ts_delta(close, n=5), ts_mean(close, n=5), 0)"
    )
    assert combined.canonical == "(ts_mean(close, n=5) + ts_rank(volume, n=5))"
    assert combined.parent_ids == (parent.ast_hash, other.ast_hash)


def test_generate_all_six_categories_is_deterministic_and_deduplicated():
    parent = _parent()
    mutator = FactorMutator(
        VariantConfig(windows=(5, 10, 20)),
    )

    first = mutator.generate(parent)
    second = mutator.generate(parent)

    assert {item.operator for item in first} == {
        "window",
        "time_series",
        "cross_section",
        "nonlinear",
        "conditional",
        "combination",
    }
    assert [item.to_dict() for item in first] == [item.to_dict() for item in second]
    assert len({item.ast_hash for item in first}) == len(first)
    assert all(item.parent_ids for item in first)
    assert all(item.hypothesis for item in first)
    assert all(item.complexity.nodes > 0 for item in first)


def test_mutator_rejects_unsafe_parent_operator_and_parameter_bounds():
    mutator = FactorMutator(VariantConfig(windows=(5, 10)))
    unsafe = "ts_mean(future_close, 5)"

    with pytest.raises(CanonicalizationError):
        mutator.mutate_time_series(unsafe, "ts_delta", 5)
    with pytest.raises(CanonicalizationError):
        mutator.mutate_window(_parent(), -5)
    with pytest.raises(CanonicalizationError):
        mutator.mutate_time_series(_parent(), "ts_delta", 20)
    with pytest.raises(CanonicalizationError):
        mutator.mutate_cross_section(_parent(), "cs_unknown")
    with pytest.raises(CanonicalizationError):
        mutator.combine(_parent(), _parent(), "**")


def test_mutation_depth_limit_rejects_unbounded_wrapping():
    mutator = FactorMutator(VariantConfig(max_depth=2))
    parent = _parent()

    with pytest.raises(CanonicalizationError, match="depth"):
        mutator.mutate_cross_section(parent, "cs_rank")


def test_llm_proposal_only_supplies_hypothesis_not_promotion():
    proposal = validate_proposal(
        FactorProposal(
            "close + volume",
            rationale="price-volume confirmation",
        ),
        ProposalConfig(),
    )

    assert proposal.accepted
    assert proposal.ast_hash == build_candidate("volume + close").ast_hash
    assert proposal.hypothesis == "price-volume confirmation"
    assert proposal.complexity["nodes"] == 3
    assert not hasattr(proposal, "promotion_status")
