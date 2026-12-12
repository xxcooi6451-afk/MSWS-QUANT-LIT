"""Real search smoke tests for complete trial-ledger wiring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.services.advanced_mining.bayes_search import BayesianFactorMiner
from quant.services.advanced_mining.ensemble import EnsembleFactorMiner
from quant.services.advanced_mining.gp_search import GPConfig, GPFactorMiner
from quant.services.advanced_mining.mcts_search import MCTSFactorMiner
from quant.services.advanced_mining.pipeline import (
    _collect_trial_ledger,
    _merge_proposal_hypotheses,
    run_advanced_factor_mining,
)


def _panel(n_dates: int = 80, n_assets: int = 12):
    rng = np.random.default_rng(31)
    dates = pd.date_range("2024-01-02", periods=n_dates, freq="B")
    assets = [f"S{i:02d}" for i in range(n_assets)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_dates, n_assets)), axis=0)),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.3, (n_dates, n_assets)),
        index=dates,
        columns=assets,
    )
    panel = {
        "close": close,
        "volume": volume,
        "open": close * 0.999,
        "high": close * 1.002,
        "low": close * 0.998,
        "amount": close * volume,
    }
    return panel, close.pct_change().shift(-1)


def test_gp_run_returns_every_unique_trial_and_reevaluation():
    panel, forward = _panel()
    miner = GPFactorMiner(
        panel,
        forward,
        GPConfig(
            population_size=2,
            generations=1,
            tournament_size=1,
            elitism=1,
            seed_expressions=["close", "ts_mean(close, 2)"],
            apply_correction=False,
        ),
    )

    best = miner.run(n_jobs=1)

    ledger = best.trial_ledger
    assert ledger is not None
    assert ledger["n_trials"] >= 2
    assert ledger["n_evaluations"] >= 4
    assert ledger["n_trials"] <= ledger["n_evaluations"]


def test_bayes_run_records_optuna_and_final_reevaluation():
    pytest.importorskip("optuna")
    panel, forward = _panel()
    miner = BayesianFactorMiner(
        panel,
        forward,
        study_name="trial_ledger_test",
    )

    result = miner.run(n_trials=2)

    ledger = result["trial_ledger"]
    assert result["best_expression"].startswith("bayes_")
    assert result["n_trials"] == 2
    assert ledger["n_trials"] == 2
    assert ledger["n_evaluations"] == 3


def test_mcts_run_uses_total_reward_and_records_simulations():
    panel, forward = _panel()
    miner = MCTSFactorMiner(
        panel,
        forward,
        max_iterations=2,
        max_depth=2,
    )

    expression, value = miner.search()

    ledger = miner.trial_ledger.to_dict()
    assert expression is not None
    assert np.isfinite(value)
    assert np.isfinite(miner.root.total_reward)
    assert miner.root.visits == 3
    assert ledger["n_evaluations"] == 3
    assert 1 <= ledger["n_trials"] <= 3


def test_gp_and_mcts_generators_only_use_available_panel_features():
    panel, forward = _panel()
    panel.pop("amount")
    gp = GPFactorMiner(panel, forward, GPConfig(population_size=2))
    mcts = MCTSFactorMiner(panel, forward, max_iterations=1)

    for miner in (gp, mcts):
        assert set(miner.generator.features) == set(panel)
        assert "amount" not in miner.generator.features


def test_ensemble_combines_all_method_ledgers_without_top_k_truncation():
    pytest.importorskip("optuna")
    panel, forward = _panel()
    ensemble = EnsembleFactorMiner(
        panel,
        forward,
        methods=["gp", "bayes", "mcts"],
    )

    ensemble.run_all(
        gp={
            "population_size": 2,
            "generations": 1,
            "tournament_size": 1,
            "elitism": 1,
            "seed_expressions": ["close", "ts_mean(close, 2)"],
            "apply_correction": False,
        },
        bayes={"n_trials": 2},
        mcts={"max_iterations": 2},
    )
    ledger = _collect_trial_ledger(ensemble.results)
    candidates = ensemble.get_best_factors(top_k=3)

    assert ledger["coverage_status"] == "complete"
    assert ledger["n_evaluations"] == 10
    assert ledger["n_trials"] >= 5
    assert len(candidates) == 3
    assert {item["method"] for item in candidates} == {"gp", "bayes", "mcts"}


def test_pipeline_seed_reproduces_all_stochastic_search_ledgers():
    pytest.importorskip("optuna")
    panel, forward = _panel()
    kwargs = {
        "methods": ["gp", "bayes", "mcts"],
        "save_results": False,
        "apply_fdr": False,
        "purged_cv": False,
        "gp_seed_expressions": ["close", "ts_mean(close, 2)"],
        "method_configs": {
            "gp": {
                "population_size": 2,
                "generations": 1,
                "tournament_size": 1,
                "elitism": 1,
                "apply_correction": False,
            },
            "bayes": {"n_trials": 2},
            "mcts": {"max_iterations": 2},
        },
        "seed": 47,
    }

    first = run_advanced_factor_mining(panel, forward, **kwargs)
    second = run_advanced_factor_mining(panel, forward, **kwargs)

    assert first["trial_ledger"] == second["trial_ledger"]

    def candidate_signature(result):
        return [
            {
                key: value
                for key, value in factor.items()
                if key not in {"factor_panel", "factor_builder"}
            }
            for factor in result["factors"]
        ]

    assert candidate_signature(first) == candidate_signature(second)


def test_merge_proposal_hypotheses_preserves_all_and_incomplete_methods():
    from quant.common.reproducibility import TrialLedger

    ledger = TrialLedger("test").to_dict()
    ledger["coverage_status"] = "incomplete"
    ledger["incomplete_methods"] = ["bayes"]

    merged = _merge_proposal_hypotheses(
        ledger,
        [
            {"expression": "close", "source": "test"},
            {"expression": "volume", "source": "test"},
        ],
    )

    assert merged["n_trials"] == 2
    assert merged["coverage_status"] == "incomplete"
    assert merged["incomplete_methods"] == ["bayes"]
