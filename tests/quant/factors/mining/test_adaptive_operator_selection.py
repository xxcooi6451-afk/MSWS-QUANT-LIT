"""Tests for reward-driven operator selection (Phase 3 feature).

``adaptive_operator_selector`` existed but was never wired into the search;
these tests cover both the credit-assignment primitive and the integration.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

_WS_TMP = Path(__file__).resolve().parents[4] / ".test_artifacts"


# --- credit assignment primitive ---

def test_reward_operation_credits_target_only():
    from quant.factors.mining.gp_v2.operators.adaptive_operator_selector import (
        GeneticOperatorManager,
    )
    mgr = GeneticOperatorManager()
    mgr.reward_operation("crossover", 0.5)
    mgr.reward_operation("crossover", 0.5)
    mgr.reward_operation("mutation", -0.1)

    cross = mgr.selector.credits["crossover"]
    mut = mgr.selector.credits["mutation"]
    repro = mgr.selector.credits["reproduction"]

    assert cross.usage_count == 2
    assert cross.success_count == 2
    assert abs(cross.credit - 0.5) < 1e-12

    assert mut.usage_count == 1
    assert mut.success_count == 0

    # Untouched operator keeps its initial credit and zero usage
    assert repro.usage_count == 0
    assert repro.credit == 1.0


def test_reward_operation_ignores_unknown_operator():
    from quant.factors.mining.gp_v2.operators.adaptive_operator_selector import (
        GeneticOperatorManager,
    )
    mgr = GeneticOperatorManager()
    mgr.reward_operation("not_an_operator", 1.0)  # must not raise
    assert all(c.usage_count == 0 for c in mgr.selector.credits.values())


def test_selector_probabilities_stay_normalised():
    from quant.factors.mining.gp_v2.operators.adaptive_operator_selector import (
        GeneticOperatorManager,
    )
    mgr = GeneticOperatorManager()
    for _ in range(40):
        mgr.select_operation()
        mgr.reward_operation(mgr.last_operation, 0.3)
    total = sum(mgr.selector.probabilities.values())
    assert abs(total - 1.0) < 1e-9
    assert all(p >= mgr.selector.min_prob - 1e-12
               for p in mgr.selector.probabilities.values())


def test_selector_strategies_all_select_valid_operator():
    from quant.factors.mining.gp_v2.operators.adaptive_operator_selector import (
        AdaptiveOperatorSelector,
    )
    for strategy in ("sab", "ucb", "ap"):
        sel = AdaptiveOperatorSelector(
            ["mutation", "crossover", "reproduction"], strategy=strategy)
        for _ in range(20):
            assert sel.select() in sel.operators


# --- search integration ---

def _panels(n=140, m=18, seed=77):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = ["A%03d" % i for i in range(m)]
    close = pd.DataFrame(
        np.cumprod(1 + rng.randn(n, m) * 0.02, axis=0) * 100,
        index=dates, columns=assets)
    volume = pd.DataFrame(
        rng.randint(100_000, 1_000_000, (n, m)), index=dates, columns=assets)
    fwd = close.pct_change(5).shift(-5)
    return close, volume, fwd


def test_search_disabled_has_no_operator_manager():
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search

    searcher = GPv2Search(GPv2Config(
        population_size=10, max_generations=2, max_depth=3, n_jobs=1))
    assert searcher.operator_manager is None


def test_search_enabled_builds_manager_with_strategy():
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search

    searcher = GPv2Search(GPv2Config(
        population_size=10, max_generations=2, max_depth=3, n_jobs=1,
        use_adaptive_operator_selection=True,
        operator_selection_strategy="ucb"))
    assert searcher.operator_manager is not None
    assert searcher.operator_manager.selector.strategy == "ucb"


def test_search_records_operator_usage_and_credits():
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search

    close, volume, fwd = _panels()
    searcher = GPv2Search(GPv2Config(
        population_size=16, max_generations=4, max_depth=3, n_jobs=1,
        use_adaptive_operator_selection=True))
    searcher.fit(close, fwd)

    credits = searcher.operator_manager.selector.credits
    total_usage = sum(c.usage_count for c in credits.values())
    assert total_usage > 0, "no operator was credited"
    # Usage recorded during offspring generation should have been cleared on
    # the following generation's evaluation (or hold the last generation).
    assert isinstance(searcher._op_usage, dict)


def test_mining_config_passthrough():
    from quant.factors.mining.factor_library.auto_mining import MiningConfig

    cfg = MiningConfig(use_adaptive_operator_selection=True,
                       operator_selection_strategy="ap")
    assert cfg.use_adaptive_operator_selection is True
    assert cfg.operator_selection_strategy == "ap"
    # Default stays off so existing behaviour is unchanged
    assert MiningConfig().use_adaptive_operator_selection is False
