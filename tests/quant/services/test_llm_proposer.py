"""Tests for the LLM factor proposer (Phase 3.2)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quant.services.advanced_mining.gp_adapter import GPConfig, GPFactorMiner
from quant.services.advanced_mining.llm_proposer import (
    FactorProposal,
    FactorProposer,
    ProposalConfig,
    ProposalParseError,
    build_proposal_messages,
    canonicalize,
    cluster_proposals,
    dedupe_proposals,
    fallback_candidates,
    name_factor_clusters,
    parse_proposals,
    propose_and_seed,
    propose_gp_v2_seeds,
    screen_proposals,
    seed_gp_population,
    to_gp_v2_seed,
    validate_proposal,
)
from quant.services.advanced_mining.unified_evaluator import UnifiedEvaluator


def _panel(n_dates: int = 180, n_symbols: int = 4, seed: int = 3) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    symbols = [f"S{i}" for i in range(n_symbols)]
    returns = rng.normal(0.0005, 0.02, (n_dates, n_symbols))
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=symbols
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.4, (n_dates, n_symbols)), index=dates, columns=symbols
    )
    return {"close": close, "volume": volume}


@pytest.fixture(scope="module")
def evaluator() -> UnifiedEvaluator:
    panel = _panel()
    forward = panel["close"].pct_change(1).shift(-1)
    return UnifiedEvaluator(panel, forward)


# -- parsing -----------------------------------------------------------------


def test_parse_proposals_from_plain_json():
    raw = json.dumps(
        {
            "proposals": [
                {"expression": "ts_mean(close, 20)", "rationale": "trend"},
                {"expression": "ts_rank(volume, 5)"},
            ]
        }
    )
    proposals = parse_proposals(raw)
    assert [p.expression for p in proposals] == [
        "ts_mean(close, 20)",
        "ts_rank(volume, 5)",
    ]
    assert proposals[0].rationale == "trend"
    assert all(p.source == "llm" for p in proposals)


def test_parse_proposals_from_fenced_json_and_bare_list():
    fenced = "```json\n[{\"expression\": \"ts_std(close, 10)\"}]\n```"
    assert parse_proposals(fenced)[0].expression == "ts_std(close, 10)"

    bare = json.dumps([{"expr": "ts_delta(close, 5)"}])
    assert parse_proposals(bare)[0].expression == "ts_delta(close, 5)"


def test_parse_proposals_falls_back_to_expression_regex():
    text = 'Here you go: "expression": "ts_mean(volume, 30)" hope it helps'
    assert parse_proposals(text)[0].expression == "ts_mean(volume, 30)"


def test_parse_proposals_rejects_garbage():
    with pytest.raises(ProposalParseError):
        parse_proposals("no JSON or expressions here")
    with pytest.raises(ProposalParseError):
        parse_proposals("")


# -- validation / canonicalisation -------------------------------------------


def test_validate_rejects_lookahead_and_syntax_errors():
    cfg = ProposalConfig()
    lookahead = validate_proposal(FactorProposal("ts_mean(future_close, 20)"), cfg)
    assert not lookahead.accepted
    assert "look-ahead" in (lookahead.error or "")

    broken = validate_proposal(FactorProposal("ts_mean(close,"), cfg)
    assert not broken.accepted
    assert "invalid expression" in (broken.error or "")

    too_long = validate_proposal(FactorProposal("ts_mean(close, 20)"), ProposalConfig(max_expression_length=5))
    assert not too_long.accepted


def test_canonicalize_sorts_commutative_operands():
    assert canonicalize("close + volume") == canonicalize("volume + close")
    assert canonicalize("ts_mean(close, 5)") == canonicalize("ts_mean(close, n=5)")
    # subtraction is not commutative
    assert canonicalize("close - volume") != canonicalize("volume - close")


def test_to_gp_v2_seed_maps_supported_operators_only():
    assert to_gp_v2_seed("ts_mean(close, 20)") == "(ts_mean_20 close)"
    assert to_gp_v2_seed("ts_rank(volume, 5) + 1") == "(add (ts_rank_5 volume) 1)"
    assert to_gp_v2_seed("ts_max(close, 20) - ts_min(close, 20)") == (
        "(sub (ts_max_20 close) (ts_min_20 close))"
    )
    # gp_v2's seeder has no ts_zscore / ts_corr implementation: drop, do not degrade
    assert to_gp_v2_seed("ts_zscore(close, 20)") is None
    assert to_gp_v2_seed("ts_corr(close, volume, 10)") is None
    assert to_gp_v2_seed("ts_mean(close,") is None


def test_propose_gp_v2_seeds_end_to_end(evaluator):
    panel = _panel()
    forward = panel["close"].pct_change(1).shift(-1)

    def fake_llm(_messages):
        return json.dumps(
            {
                "proposals": [
                    {"expression": "ts_mean(close, 10)"},
                    {"expression": "ts_rank(volume, 5)"},
                    {"expression": "ts_zscore(close, 20)"},  # unsupported by gp_v2
                    {"expression": "ts_corr(close, volume, 10)"},  # unsupported
                ]
            }
        )

    seeds = propose_gp_v2_seeds(
        panel,
        forward,
        proposer=FactorProposer(llm_call=fake_llm),
        config=ProposalConfig(min_icir=0.0, max_seed=5),
        evaluator=evaluator,
    )
    assert seeds
    assert all(seed.startswith("(") for seed in seeds)
    assert not any("zscore" in seed for seed in seeds)
    assert not any("corr" in seed for seed in seeds)


def test_dedupe_proposals_keeps_first_occurrence():
    items = [
        FactorProposal("close + volume", canonical=canonicalize("close + volume")),
        FactorProposal("volume + close", canonical=canonicalize("volume + close")),
        FactorProposal("close - volume", canonical=canonicalize("close - volume")),
    ]
    kept = dedupe_proposals(items)
    assert [p.expression for p in kept] == ["close + volume", "close - volume"]


# -- proposer ----------------------------------------------------------------


def test_build_proposal_messages_includes_grammar_and_known_factors():
    messages = build_proposal_messages(
        n_candidates=3,
        existing_factors=["ts_mean(close, 20)"],
        market_context="A-share momentum regime",
    )
    assert messages[0]["role"] == "system"
    body = messages[1]["content"]
    assert "ts_mean" in body
    assert "ts_mean(close, 20)" in body
    assert "A-share momentum regime" in body
    assert "JSON" in body


def test_proposer_uses_injected_llm_call():
    calls: list[list[dict]] = []

    def fake_llm(messages):
        calls.append(list(messages))
        return json.dumps(
            {
                "proposals": [
                    {"expression": "ts_zscore(close, 20)", "rationale": "x"},
                    {"expression": "close + volume"},
                    {"expression": "volume + close"},  # duplicate after canonicalisation
                ]
            }
        )

    proposals = FactorProposer(ProposalConfig(), llm_call=fake_llm).propose()
    assert calls and calls[0][0]["role"] == "system"
    expressions = [p.expression for p in proposals]
    assert "ts_zscore(close, 20)" in expressions
    assert len(expressions) == 2  # commutative duplicate dropped
    assert all(p.accepted for p in proposals)


def test_proposer_falls_back_without_llm():
    def boom(_messages):
        raise RuntimeError("no api key")

    proposer = FactorProposer(
        ProposalConfig(n_candidates=4, random_seed=11), llm_call=boom
    )
    proposals = proposer.propose()
    assert proposals
    assert all(p.source == "fallback" for p in proposals)
    assert all(p.accepted for p in proposals)
    assert proposer.last_error and "RuntimeError" in proposer.last_error


def test_fallback_is_deterministic():
    first = [p.expression for p in fallback_candidates(ProposalConfig(random_seed=5))]
    second = [p.expression for p in fallback_candidates(ProposalConfig(random_seed=5))]
    assert first == second


# -- screening / GP seeding --------------------------------------------------


def test_screen_proposals_filters_and_scores(evaluator):
    proposals = [
        FactorProposal("ts_mean(close, 5)"),
        FactorProposal("ts_rank(volume, 10)"),
    ]
    passed = screen_proposals(
        proposals, evaluator, min_icir=0.0, dedupe_correlation=False
    )
    assert len(passed) == 2
    assert all("icir" in p.metrics for p in passed)

    impossible = screen_proposals(evaluator=evaluator, proposals=proposals, min_icir=1e9)
    assert impossible == []


def test_screen_proposals_removes_correlated_duplicates(evaluator):
    proposals = [
        FactorProposal("ts_mean(close, 5)"),
        FactorProposal("ts_mean(close, 5) * 2"),
    ]
    passed = screen_proposals(
        proposals,
        evaluator,
        min_icir=0.0,
        dedupe_correlation=True,
        correlation_threshold=0.9,
    )
    assert len(passed) == 1


def test_seed_gp_population_preserves_size(evaluator):
    panel = _panel()
    miner = GPFactorMiner(
        panel,
        panel["close"].pct_change(1).shift(-1),
        GPConfig(population_size=6, generations=1, max_depth=2, max_nodes=7,
                 seed=7),
    )
    miner.initialize_population()
    before = len(miner.population)

    seeded = seed_gp_population(
        miner,
        [FactorProposal("ts_mean(close, 20)"), FactorProposal("ts_rank(volume, 5)")],
    )
    assert len(seeded) == 2
    assert len(miner.population) == before
    seeded_exprs = {str(ind.expression) for ind in miner.population[:2]}
    assert str(seeded[0].expression) in seeded_exprs


def test_seed_gp_population_accepts_one_shot_iterables():
    panel = _panel()
    miner = GPFactorMiner(
        panel,
        panel["close"].pct_change(1).shift(-1),
        GPConfig(
            population_size=6,
            generations=1,
            max_depth=2,
            max_nodes=7,
            seed=3,
        ),
    )
    proposals = (FactorProposal("ts_mean(close, 5)") for _ in range(1))

    seeded = seed_gp_population(miner, proposals)

    assert [str(item.expression) for item in seeded] == ["ts_mean(close, n=5)"]


def test_gp_config_seed_makes_population_reproducible(evaluator):
    """同一 seed 必须产生同一初始种群（GP 挖掘可复现）。"""
    panel = _panel()

    def population(seed: int) -> list[str]:
        miner = GPFactorMiner(
            panel,
            panel["close"].pct_change(1).shift(-1),
            GPConfig(population_size=5, generations=1, max_depth=2,
                     max_nodes=7, seed=seed),
        )
        miner.initialize_population()
        return [str(ind.expression) for ind in miner.population]

    assert population(11) == population(11)
    assert population(11) != population(12)


def test_propose_and_seed_end_to_end(evaluator):
    panel = _panel()
    miner = GPFactorMiner(
        panel,
        panel["close"].pct_change(1).shift(-1),
        GPConfig(population_size=8, generations=1, max_depth=2, max_nodes=7),
    )
    miner.initialize_population()

    def fake_llm(_messages):
        return json.dumps(
            {
                "proposals": [
                    {"expression": "ts_zscore(close, 20)", "rationale": "reversal"},
                    {"expression": "ts_rank(volume, 10)", "rationale": "liquidity"},
                    {"expression": "ts_mean(future_close, 20)"},  # rejected
                ]
            }
        )

    outcome = propose_and_seed(
        miner,
        proposer=FactorProposer(llm_call=fake_llm),
        config=ProposalConfig(min_icir=0.0, max_seed=2),
    )
    assert outcome.error is None
    assert len(outcome.proposals) == 3
    assert outcome.seeded_count >= 1
    assert len(miner.population) == 8
    assert all(ind.fitness == 0.0 for ind in outcome.seeded)


# -- semantic cluster labelling ----------------------------------------------


def _cluster_panels(evaluator: UnifiedEvaluator) -> dict[str, pd.DataFrame]:
    return {
        "ts_mean(close, 5)": evaluator.evaluate_expression("ts_mean(close, 5)"),
        "ts_mean(close, 5) * 2": evaluator.evaluate_expression("ts_mean(close, 5) * 2"),
        "ts_rank(volume, 10)": evaluator.evaluate_expression("ts_rank(volume, 10)"),
        "ts_std(volume, 10)": evaluator.evaluate_expression("ts_std(volume, 10)"),
    }


def test_name_factor_clusters_heuristic_labels(evaluator):
    clusters = name_factor_clusters(
        _cluster_panels(evaluator), use_llm=False, threshold=0.6
    )
    assert clusters
    assert sum(c.size for c in clusters) == 4
    assert all(c.name for c in clusters)
    # representative must be a member of its own cluster
    assert all(c.representative in c.members for c in clusters)
    assert all(c.to_dict()["source"] == "heuristic" for c in clusters)


def test_name_factor_clusters_uses_injected_llm(evaluator):
    def fake_llm(messages):
        ids = [
            int(line.split()[1])
            for line in messages[1]["content"].splitlines()
            if line.startswith("cluster ")
        ]
        assert ids
        return json.dumps(
            {
                "clusters": [
                    {"cluster_id": cid, "name": f"簇{cid}", "explanation": "test"}
                    for cid in ids
                ]
            }
        )

    clusters = name_factor_clusters(
        _cluster_panels(evaluator), llm_call=fake_llm, threshold=0.6
    )
    assert clusters
    assert all(c.source == "llm" for c in clusters)
    assert all(c.name.startswith("簇") for c in clusters)
    assert all(c.explanation == "test" for c in clusters)


def test_name_factor_clusters_falls_back_when_llm_fails(evaluator):
    def boom(_messages):
        raise RuntimeError("no api key")

    clusters = name_factor_clusters(
        _cluster_panels(evaluator), llm_call=boom, threshold=0.6
    )
    assert clusters
    assert all(c.source == "heuristic" for c in clusters)


def test_cluster_proposals_round_trip(evaluator):
    proposals = [
        FactorProposal("ts_mean(close, 5)"),
        FactorProposal("ts_mean(close, 5) * 2"),
        FactorProposal("ts_rank(volume, 10)"),
        FactorProposal("future_close"),  # rejected proposal must be skipped
    ]
    proposals[3] = proposals[3].with_error("look-ahead risk")

    clusters = cluster_proposals(
        proposals, evaluator, use_llm=False, threshold=0.6
    )
    assert clusters
    assert sum(c.size for c in clusters) == 3
