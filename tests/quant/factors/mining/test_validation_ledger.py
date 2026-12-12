"""Contracts for panel validation, complete trials, FDR and final holdout."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.common.reproducibility import (
    FinalHoldoutGuard,
    HoldoutContaminationError,
    TrialLedger,
)
from quant.factors.mining.factor_library.auto_mining import (
    AutoMiningPipeline,
    MiningConfig,
    MiningTask,
)
from quant.factors.mining.gp_v2.initialization.heuristic_seeding import (
    ExpressionTree,
)
from quant.factors.mining.gp_v2.search.gp_v2_search import (
    GPv2Config,
    GPv2Search,
)
from quant.factors.mining.gp_v2.unified_search import GPv2UnifiedSearch


def _panel(n_dates=120, n_assets=12, seed=23):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n_dates, freq="B")
    assets = [f"S{i:02d}" for i in range(n_assets)]
    signal = rng.normal(size=(n_dates, n_assets))
    signal -= signal.mean(axis=1, keepdims=True)
    close = pd.DataFrame(
        100.0 + np.linspace(0.0, 5.0, n_dates)[:, None] + signal,
        index=dates,
        columns=assets,
    )
    forward = pd.DataFrame(
        0.02 * signal + rng.normal(0.0, 0.004, signal.shape),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.lognormal(15.0, 0.3, signal.shape), index=dates, columns=assets
    )
    return {
        "close": close,
        "volume": volume,
        "open": close * 0.999,
        "high": close * 1.004,
        "low": close * 0.996,
        "vwap": close * 1.001,
        "turnover": volume / 1_000_000.0,
    }, forward


def _candidate(expression="close"):
    return SimpleNamespace(
        expression=expression,
        icir=1.0,
        stability=0.8,
        decay=0.5,
        turnover=0.2,
        fitness=[1.0, 0.8, 0.5, 0.2],
    )


def _pipeline(tmp_path, **overrides):
    values = {
        "db_path": str(tmp_path / "factors.db"),
        "results_dir": str(tmp_path / "results"),
        "use_panel_ic": True,
        "n_purged_folds": 3,
        "extended_metrics": False,
        "enable_dedup": False,
        "enable_checkpoint": False,
        "correction_method": "none",
        "min_is_icir": -99.0,
        "min_oos_icir": -99.0,
        "entry_p_value": 1.0,
    }
    values.update(overrides)
    return AutoMiningPipeline(MiningConfig(**values))


def test_trial_ledger_counts_unique_expression_parameter_combinations():
    ledger = TrialLedger("unit")
    ledger.record("close", {"window": 20}, source="gp", p_value=0.01)
    ledger.record("close", {"window": 20}, source="gp", p_value=0.01)
    ledger.record("close", {"window": 10}, source="gp", p_value=0.02)
    ledger.record("open", {"window": 20}, source="gp", p_value=0.03)

    snapshot = ledger.to_dict()
    restored = TrialLedger.from_dict(snapshot)

    assert snapshot["n_trials"] == 3
    assert snapshot["n_evaluations"] == 4
    assert len(snapshot["trials"]) == 3
    assert restored.to_dict()["n_trials"] == 3
    assert restored.to_dict()["n_evaluations"] == 4


def test_gp_search_ledger_exceeds_returned_best_and_tracks_batch_reevaluation():
    panel, forward = _panel(n_dates=36)
    search = GPv2Search(GPv2Config(
        population_size=3,
        max_generations=1,
        n_jobs=1,
        use_panel_ic=False,
        resume_from_checkpoint=False,
    ))
    search.set_raw_panel(panel)
    search.evaluator.set_data(panel["close"], forward)
    search.population = [
        ExpressionTree.from_lisp("close"),
        ExpressionTree.from_lisp("open"),
        ExpressionTree.from_lisp("close"),
    ]

    search._evaluate_population()
    search._evaluate_population()
    ledger = search.trial_ledger.to_dict()

    assert ledger["n_trials"] == 2
    # Two unique expressions are actually evaluated in each of two batches.
    # The duplicate ``close`` within each batch is served by the local memo.
    assert ledger["n_evaluations"] == 4


def test_auto_mining_stores_search_trial_ledger(tmp_path, monkeypatch):
    panel, forward = _panel()
    pipe = _pipeline(tmp_path)
    task = pipe.create_task(panel, forward)
    expected = {
        "trial_family": "gp_v2",
        "n_trials": 37,
        "n_evaluations": 51,
        "trials": [],
    }

    monkeypatch.setattr(GPv2UnifiedSearch, "search", lambda _self: None)
    monkeypatch.setattr(
        GPv2UnifiedSearch,
        "get_best_factors",
        lambda _self, *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        GPv2UnifiedSearch, "get_trial_ledger", lambda _self: expected,
    )
    try:
        pipe._run_search(task)
        assert task.metadata["trial_ledger"] == expected
    finally:
        pipe.close()


def test_panel_validation_uses_cross_sectional_rank_ic_for_is_oos_and_cv(tmp_path):
    panel, forward = _panel()
    pipe = _pipeline(tmp_path)
    task = pipe.create_task(panel, forward)

    try:
        validated = pipe._validate_factors(task, [_candidate()])

        assert len(validated) == 1
        result = validated[0]
        assert result["validation_mode"] == "panel_rank_ic"
        assert result["is_report"].n_periods > 20
        assert result["oos_report"].n_periods > 10
        assert result["is_icir"] > 1.0
        assert result["cv_result"] is not None
        assert task.metadata["purged_cv"]["status"] == "ok"
    finally:
        pipe.close()


def test_fdr_uses_declared_full_family_and_blocks_failed_candidates(tmp_path):
    pipe = _pipeline(
        tmp_path,
        correction_method="bh_fdr",
        correction_alpha=0.05,
        drop_failed_correction=False,
    )
    task = MiningTask(config=pipe.config)
    task.metadata["trial_ledger"] = {"trial_family": "gp_v2", "n_trials": 10}
    candidates = [
        {"expression": "a", "p_value": 0.001, "passes_validation": True},
        {"expression": "b", "p_value": 0.005, "passes_validation": True},
        {"expression": "c", "p_value": 0.04, "passes_validation": True},
    ]

    try:
        corrected = pipe._apply_multiple_testing_correction(task, candidates)
        eligible = pipe._production_candidates(task, corrected)

        assert task.metadata["correction"]["n_tests"] == 10
        assert task.metadata["correction"]["trial_family"] == "gp_v2"
        assert len(corrected) == 3
        assert [f["expression"] for f in eligible] == ["a", "b"]
        assert corrected[2]["correction_passed"] is False
    finally:
        pipe.close()


def test_correction_error_fails_closed_for_production(tmp_path):
    pipe = _pipeline(tmp_path, correction_method="not-a-method")
    task = MiningTask(config=pipe.config)
    candidates = [{"expression": "a", "p_value": 0.001}]

    try:
        corrected = pipe._apply_multiple_testing_correction(task, candidates)

        assert len(corrected) == 1
        assert pipe._production_candidates(task, corrected) == []
        assert corrected[0]["correction_passed"] is False
    finally:
        pipe.close()


def test_final_holdout_guard_blocks_reuse_across_instances(tmp_path):
    state_path = tmp_path / "holdout.json"

    result = FinalHoldoutGuard(state_path).evaluate_once("snapshot-a", lambda: 42)

    assert result == 42
    with pytest.raises(HoldoutContaminationError, match="already"):
        FinalHoldoutGuard(state_path).evaluate_once("snapshot-a", lambda: 43)


def test_auto_mining_isolates_and_consumes_final_holdout_once(tmp_path, monkeypatch):
    panel, forward = _panel()
    pipe = _pipeline(tmp_path, holdout_fraction=0.2)
    search_lengths = []

    def fake_search(task):
        search_lengths.append(len(task.panel["close"]))
        return [_candidate()]

    monkeypatch.setattr(pipe, "_run_search", fake_search)
    first = pipe.create_task(panel, forward)
    second = pipe.create_task(panel, forward)
    pipe._tasks[first.task_id] = first
    pipe._tasks[second.task_id] = second

    try:
        completed = pipe.run_task(first.task_id)

        assert completed.status == "completed"
        assert search_lengths[0] == 96
        assert len(completed.holdout_panel["close"]) == 24
        assert completed.metadata["final_holdout"]["status"] == "evaluated"
        assert completed.stored_factors

        with pytest.raises(HoldoutContaminationError, match="already"):
            pipe.run_task(second.task_id)
        assert second.status == "failed"
    finally:
        pipe.close()


def test_advanced_pipeline_counts_evaluated_candidates_not_returned_top(monkeypatch):
    from quant.services.advanced_mining.ensemble import EnsembleFactorMiner
    from quant.services.advanced_mining.pipeline import run_advanced_factor_mining

    saved = {
        "name": "winner",
        "formula": "winner",
        "score": 1.0,
        "metrics": {"p_value": 0.01},
    }

    def fake_run_all(self, **_kwargs):
        self.results = {
            "greedy": {
                "candidates_evaluated": 25,
                "saved": [saved],
                "evaluated": [
                    {"name": f"expr-{i}", "metrics": {}} for i in range(25)
                ],
            }
        }
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    panel, forward = _panel()

    result = run_advanced_factor_mining(
        panel,
        forward,
        methods=["greedy"],
        save_results=False,
        purged_cv=False,
        apply_fdr=True,
        fdr_alpha=0.05,
    )

    assert result["statistics"]["total_candidates"] == 25
    assert result["statistics"]["returned_candidates"] == 1
    assert result["statistics"]["n_trials"] == 25
    assert result["fdr"]["n_tests"] == 25
    assert result["factors"][0]["fdr_rejected"] is False


def test_advanced_persistence_rejects_fdr_failures(monkeypatch, tmp_path):
    from quant.services.advanced_mining import pipeline as advanced_pipeline

    stored = []
    monkeypatch.setattr(
        advanced_pipeline,
        "store_factor",
        lambda *args, **kwargs: stored.append((args, kwargs)),
    )
    factor_panel = pd.DataFrame({"S0": [1.0, 2.0]})
    candidates = []
    for expression, rejected in (("good", True), ("bad", False)):
        candidates.append({
            "method": "gp",
            "expression": expression,
            "formula": expression,
            "score": 1.0,
            "diagnostics": {},
            "factor_panel": factor_panel,
            "fdr_rejected": rejected,
        })

    saved = advanced_pipeline._persist_best_factors(candidates, tmp_path)

    assert saved == 1
    assert len(stored) == 1


def test_advanced_incomplete_ledger_fails_closed(monkeypatch):
    from quant.services.advanced_mining.ensemble import EnsembleFactorMiner
    from quant.services.advanced_mining.pipeline import run_advanced_factor_mining

    def fake_run_all(self, **_kwargs):
        self.results = {"gp": {"error": "search failed"}}
        return self.results

    candidate = {
        "method": "gp",
        "expression": "close",
        "formula": "close",
        "score": 1.0,
        "diagnostics": {"p_value": 0.001},
        "factor_panel": None,
    }
    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    monkeypatch.setattr(
        EnsembleFactorMiner,
        "get_best_factors",
        lambda _self, *_args, **_kwargs: [candidate],
    )
    panel, forward = _panel()

    result = run_advanced_factor_mining(
        panel,
        forward,
        methods=["gp"],
        save_results=False,
        purged_cv=False,
        apply_fdr=True,
    )

    assert result["statistics"]["total_candidates"] is None
    assert result["statistics"]["n_trials"] == 0
    assert result["statistics"]["trial_count_status"] == "incomplete"
    assert result["fdr"]["error"] == "incomplete_trial_ledger"
    assert result["factors"][0]["fdr_rejected"] is False
