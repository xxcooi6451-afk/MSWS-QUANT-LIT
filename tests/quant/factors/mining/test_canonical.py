from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.canonical import (
    CandidateQueue,
    CanonicalConfig,
    CanonicalizationError,
    UnsupportedOperatorError,
    build_candidate,
    canonicalize_expression,
    canonicalize_gp_v2_lisp,
    normalize_expression,
    to_gp_v2_lisp,
)
from quant.factors.mining.gp_v2.initialization.heuristic_seeding import (
    ExpressionTree,
)
from quant.factors.mining.operators import OPERATORS
from quant.services.advanced_mining.bayes_search import bayes_candidate
from quant.services.advanced_mining.expression_tree import parse_expression
from quant.services.advanced_mining.llm_proposer import to_gp_v2_seed
from quant.services.advanced_mining.mcts_search import MCTSFactorMiner
from quant.services.advanced_mining.unified_evaluator import UnifiedEvaluator


def _panel() -> dict[str, pd.DataFrame]:
    index = pd.date_range("2024-01-01", periods=6)
    close = pd.DataFrame(
        {
            "A": [99.0, 100.0, 101.0, 103.0, 102.0, 105.0],
            "B": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "C": [101.0, 99.0, 98.0, 97.0, 98.0, 96.0],
        },
        index=index,
    )
    volume = pd.DataFrame(
        {
            "A": [10.0, 11.0, 12.0, 9.0, 13.0, 14.0],
            "B": [11.0, 10.0, 13.0, 12.0, 9.0, 15.0],
            "C": [12.0, 13.0, 10.0, 14.0, 11.0, 16.0],
        },
        index=index,
    )
    return {"close": close, "volume": volume}


def test_candidate_contains_lineage_hash_hypothesis_and_complexity():
    candidate = build_candidate(
        "volume + close",
        source="llm",
        parent_ids=("parent-1",),
        hypothesis="price-volume confirmation",
    )

    assert candidate.parent_ids == ("parent-1",)
    assert candidate.hypothesis == "price-volume confirmation"
    assert len(candidate.ast_hash) == 64
    assert candidate.complexity.depth == 2
    assert candidate.complexity.nodes == 3
    assert candidate.canonical == "(close + volume)"


def test_commutative_identity_and_constant_folding_share_one_hash():
    expressions = (
        "close + volume",
        "volume + close",
        "(close + 0) + (volume * 1)",
        "(0 + close) + (1 * volume)",
    )

    normalized = [normalize_expression(expression) for expression in expressions]

    assert len({item.canonical for item in normalized}) == 1
    assert len({item.ast_hash for item in normalized}) == 1
    assert canonicalize_expression("2 * (3 + 4)") == "14"


def test_candidate_queue_deduplicates_before_factor_evaluation():
    panel = _panel()
    evaluator = UnifiedEvaluator(panel, panel["close"].pct_change().shift(-1))
    queue = CandidateQueue(evaluator=evaluator, allowed_features=panel)

    first = queue.add("close + volume", source="gp_v2")
    duplicate = queue.add("volume + close", source="mcts")

    assert first is not None
    assert duplicate is None
    assert len(queue.candidates) == 1
    evaluated = queue.evaluate()
    assert list(evaluated) == [first.ast_hash]
    assert evaluator.cache_stats()["misses"] == 1
    assert evaluator.cache_stats()["hits"] == 0


def test_batch_evaluation_materializes_equivalent_ast_only_once():
    panel = _panel()
    evaluator = UnifiedEvaluator(panel, panel["close"].pct_change().shift(-1))

    results = evaluator.evaluate_batch(
        ["close + volume", "volume + close"],
        n_jobs=1,
    )

    assert set(results) == {"close + volume", "volume + close"}
    assert evaluator.cache_stats()["misses"] == 1
    assert evaluator.cache_stats()["hits"] == 1


def test_mcts_uses_the_same_canonical_evaluation_cache():
    panel = _panel()
    miner = MCTSFactorMiner(
        panel,
        panel["close"].pct_change().shift(-1),
        max_iterations=1,
        seed=5,
    )

    miner._evaluate_expression(parse_expression("close + volume"))
    miner._evaluate_expression(parse_expression("volume + close"))

    assert miner.evaluator.cache_stats()["misses"] == 1
    assert miner.evaluator.cache_stats()["hits"] == 1


def test_bayes_operator_adapter_preserves_panel_semantics():
    panel = _panel()
    evaluator = UnifiedEvaluator(panel, panel["close"].pct_change().shift(-1))

    for operator in OPERATORS:
        candidate = bayes_candidate(operator.name, 3)
        actual = evaluator.evaluate_expression(candidate.canonical)
        expected = (
            replace(operator, default_n=3)
            .apply(
                panel["close"],
                panel.get("volume"),
            )
            .replace([np.inf, -np.inf], np.nan)
        )
        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_exact=False,
            rtol=1e-10,
            atol=1e-12,
        )
        assert candidate.source == "bayes"
        assert candidate.parameters["operator"] == operator.name
        assert candidate.parameters["window"] == 3


@pytest.mark.parametrize(
    "expression",
    (
        "ts_delay(close, -1)",
        "ts_mean(future_close, 5)",
        "next_close",
        "ts_sqrt(0 - 1)",
        "ts_log(0)",
        "close / 0",
        "unknown(close)",
        "not_a_feature",
        "ts_mean(close, 0)",
        "ts_mean(close, 5.5)",
    ),
)
def test_invalid_pit_domain_feature_and_window_inputs_are_rejected(expression):
    with pytest.raises(CanonicalizationError):
        normalize_expression(expression)


def test_depth_and_node_limits_are_enforced():
    with pytest.raises(CanonicalizationError, match="depth"):
        normalize_expression(
            "ts_abs(ts_abs(ts_abs(close)))",
            config=CanonicalConfig(max_depth=3),
        )
    with pytest.raises(CanonicalizationError, match="nodes"):
        normalize_expression(
            "close + volume + open",
            config=CanonicalConfig(max_nodes=4),
        )


def test_gp_v2_adapter_rejects_unimplemented_or_mismatched_operators():
    for expression in ("ts_zscore(close, 5)", "ts_corr(close, volume, 5)"):
        with pytest.raises(UnsupportedOperatorError):
            to_gp_v2_lisp(expression)


def test_gp_v2_lisp_uses_the_same_canonical_identity():
    assert canonicalize_gp_v2_lisp("(add close volume)") == (
        canonicalize_gp_v2_lisp("(add volume close)")
    )
    assert canonicalize_gp_v2_lisp("(mul (add close 0) 1)") == "close"


def test_gp_v2_lisp_normalizes_the_legacy_default_rolling_window():
    assert canonicalize_gp_v2_lisp("(ts_rank close)") == "ts_rank(close, n=10)"
    assert canonicalize_gp_v2_lisp("(ts_rank close)") == (
        canonicalize_gp_v2_lisp("(ts_rank_10 close)")
    )


@pytest.mark.parametrize(
    "expression",
    (
        "(mystery close)",
        "(add close unknown)",
        "(add close volume) trailing",
        "(add close)",
        "(add close volume extra)",
        "(ts_mean_0 close)",
        "(ts_mean_-1 close)",
    ),
)
def test_gp_v2_lisp_rejects_unknown_invalid_and_trailing_input(expression):
    with pytest.raises(CanonicalizationError):
        canonicalize_gp_v2_lisp(expression)


def test_llm_seed_conversion_uses_the_shared_canonical_adapter():
    expression = "(volume * 1) + (close + 0)"

    assert to_gp_v2_seed(expression) == to_gp_v2_lisp(expression)
    assert to_gp_v2_seed(expression) == "(add close volume)"


@pytest.mark.parametrize("source", ("gp_v2", "bayes", "mcts", "llm"))
def test_all_search_sources_use_the_same_canonical_candidate(source):
    candidate = build_candidate("ts_mean(close, 5) + 0", source=source)

    assert candidate.canonical == "ts_mean(close, n=5)"
    assert (
        candidate.ast_hash
        == build_candidate("ts_mean(close, n=5)", source="manual").ast_hash
    )


def test_extended_cross_section_delay_and_conditional_semantics():
    panel = _panel()
    evaluator = UnifiedEvaluator(panel, panel["close"].pct_change().shift(-1))

    delayed = evaluator.evaluate_expression("ts_delay(close, 2)")
    ranked = evaluator.evaluate_expression("cs_rank(close)")
    conditional = evaluator.evaluate_expression("where(ts_delta(close, 1), close, 0)")

    pd.testing.assert_frame_equal(delayed, panel["close"].shift(2))
    pd.testing.assert_frame_equal(ranked, panel["close"].rank(axis=1))
    expected = panel["close"].where(panel["close"].diff(1) > 0, 0.0)
    pd.testing.assert_frame_equal(conditional, expected)


@pytest.mark.parametrize(
    "expression",
    (
        "ts_rank(close, 3)",
        "ts_delay(close, 2)",
        "ts_log(close - 100)",
        "ts_sqrt(ts_abs(close - 100))",
        "close / volume",
        "cs_rank(close)",
        "cs_zscore(close)",
        "where(ts_delta(close, 1), close, 0)",
    ),
)
def test_gp_v2_seed_semantics_match_shared_ast(expression):
    panel = _panel()
    evaluator = UnifiedEvaluator(panel, panel["close"].pct_change().shift(-1))
    expected = evaluator.evaluate_expression(expression)

    lisp = to_gp_v2_lisp(expression)
    actual = ExpressionTree.from_lisp(lisp).evaluate(panel)

    pd.testing.assert_frame_equal(actual, expected)
