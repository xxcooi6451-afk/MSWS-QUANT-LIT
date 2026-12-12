"""Task 2C public validation and promotion contracts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quant.common.reproducibility import HoldoutContaminationError
from quant.data.factor_store import list_factors
from quant.factors.mining import research_runner
from quant.factors.mining.research_runner import FactorResearchRunner
from quant.research.global_ledger import GlobalResearchLedger
from quant.research.sequential import SequentialValidationGate
from quant.services.advanced_mining import pipeline as advanced_pipeline
from quant.services.advanced_mining.ensemble import EnsembleFactorMiner
from quant.services.advanced_mining.llm_proposer import (
    FactorProposal,
    ProposalConfig,
)
from quant.services.advanced_mining.unified_evaluator import (
    evaluate_panel_validation,
)

METHODS = ["gp", "bayes", "mcts", "greedy"]
RESEARCH_PLAN = {
    "research_program": "advanced-validation-tests",
    "economic_hypothesis_group": "negative-close",
    "universe": "synthetic-assets-v1",
    "target": "forward_returns",
    "horizon": 1,
    "declared_family_version": "v1",
    "alpha": 0.05,
    "max_tests": 100,
}


@pytest.fixture()
def gated_runner(tmp_path):
    ledger = GlobalResearchLedger(tmp_path / "sequential.db")
    runner = FactorResearchRunner(
        run_dir=tmp_path,
        sequential_gate=SequentialValidationGate(ledger),
    )
    yield runner, dict(RESEARCH_PLAN)
    ledger.close()


def _panel(n_dates: int = 90, n_assets: int = 12):
    rng = np.random.default_rng(29)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    assets = [f"S{index:02d}" for index in range(n_assets)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_dates, n_assets)), axis=0)),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.2, (n_dates, n_assets)), index=dates, columns=assets
    )
    panel = {
        "open": close * 0.999,
        "high": close * 1.002,
        "low": close * 0.998,
        "close": close,
        "volume": volume,
        "vwap": close * 1.0001,
        "turnover": volume / 1_000_000,
    }
    forward = close.pct_change().shift(-1)
    signal = forward.shift(1).fillna(0.0) + rng.normal(
        0, 0.0001, (n_dates, n_assets)
    )
    return panel, forward, pd.DataFrame(signal, index=dates, columns=assets)


def _trending_panel(n_dates: int = 120):
    panel, _, _ = _panel(n_dates=n_dates)
    rng = np.random.default_rng(103)
    close = panel["close"]
    days = np.arange(len(close), dtype=float)[:, None]
    assets = np.arange(len(close.columns), dtype=float)[None, :]
    values = 10.0 + 5.0 * assets + 0.1 * days
    close = pd.DataFrame(
        values + rng.normal(0, 0.02, close.shape),
        index=close.index,
        columns=close.columns,
    )
    panel.update({
        "open": close * 0.999,
        "high": close * 1.002,
        "low": close * 0.998,
        "close": close,
        "vwap": close * 1.0001,
    })
    return panel, close.pct_change().shift(-1)


def _ledger(method: str, expression: str = "close") -> dict:
    return {
        "trial_family": f"test_{method}",
        "n_trials": 2,
        "n_evaluations": 2,
        "trials": [
            {
                "expression": expression if index == 0 else "unused",
                "parameters": {},
                "evaluation_count": 1,
                "p_value": 0.01,
                "status": "ok",
            }
            for index in range(2)
        ],
    }


def _install_candidates(monkeypatch, factor_panel):
    def fake_run_all(self, **_kwargs):
        self.results = {
            method: {
                "trial_ledger": _ledger(method),
                "candidates": [],
            }
            for method in self.methods
        }
        return self.results

    def fake_best(self, top_k=20):
        assert top_k == 20
        return [
            {
                "method": method,
                "expression": "close",
                "formula": "close",
                "score": 1.0,
                "diagnostics": {"p_value": 0.001},
                "factor_panel": factor_panel,
                "factor_builder": lambda panel: factor_panel.reindex(
                    index=panel["close"].index,
                    columns=panel["close"].columns,
                ),
            }
            for method in self.methods
        ]

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    monkeypatch.setattr(EnsembleFactorMiner, "get_best_factors", fake_best)


def _install_negative_close_candidates(monkeypatch):
    expression = "close * -1.0"

    def fake_run_all(self, **_kwargs):
        self.results = {
            method: {
                "trial_ledger": _ledger(method, expression),
                "candidates": [],
            }
            for method in self.methods
        }
        return self.results

    def fake_best(self, top_k=20):
        assert top_k == 20
        return [{
            "method": method,
            "expression": expression,
            "formula": expression,
            "score": 1.0,
            "diagnostics": {"p_value": 0.001},
            "factor_panel": None,
            "factor_builder": lambda panel: panel["close"] * -1.0,
        } for method in self.methods]

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    monkeypatch.setattr(EnsembleFactorMiner, "get_best_factors", fake_best)


def test_runner_revalidates_every_method_with_the_same_panel_contract(
    monkeypatch, tmp_path
):
    panel, forward, signal = _panel()
    _install_candidates(monkeypatch, signal)

    result = FactorResearchRunner(run_dir=tmp_path).run(
        panel,
        forward,
        methods=METHODS,
        holdout_fraction=0.0,
        save_results=False,
        cv_folds=3,
        seed=7,
    )

    assert {factor["method"] for factor in result["factors"]} == set(METHODS)
    for factor in result["factors"]:
        validation = factor["validation"]
        assert validation["metric"] == "panel_rank_ic"
        assert validation["turnover_objective"] == "minimize"
        assert validation["is"]["n_periods"] > 0
        assert validation["oos"]["n_periods"] > 0
        assert validation["purged_cv"]["n_folds"] == 3
        assert factor["promotion_status"] == "research_only"
        assert "holdout_disabled" in factor["promotion_blocks"]


def test_incomplete_ledger_can_only_enter_research_store(monkeypatch, tmp_path):
    panel, forward, signal = _panel()
    _install_candidates(monkeypatch, signal)
    monkeypatch.setattr(
        EnsembleFactorMiner,
        "run_all",
        lambda self, **_kwargs: self.results.update(
            {"gp": {"error": "missing ledger"}}
        ),
    )
    store = tmp_path / "store"

    result = FactorResearchRunner(run_dir=tmp_path / "run").run(
        panel,
        forward,
        methods=["gp"],
        save_results=True,
        factor_root=store,
        cv_folds=3,
    )

    assert result["saved_count"] == 0
    assert result["research_saved_count"] == 1, result["warnings"]
    assert result["simulation_candidates"] == []
    assert result["fdr"]["error"] == "incomplete_trial_ledger"
    assert "incomplete_trial_ledger" in result["factors"][0]["promotion_blocks"]
    records = list_factors(root=store)
    assert len(records) == 1
    assert records[0].zoo == "research_advanced"
    assert records[0].meta["research_only"] is True


def test_final_holdout_is_consumed_once_before_simulation_eligibility(
    monkeypatch, tmp_path, gated_runner,
):
    panel, forward = _trending_panel()
    _install_negative_close_candidates(monkeypatch)
    runner, research_plan = gated_runner
    kwargs = {
        "methods": ["mcts"],
        "holdout_fraction": 0.2,
        "save_results": False,
        "cv_folds": 3,
        "seed": 17,
        "research_plan": research_plan,
    }

    first = runner.run(panel, forward, run_id="holdout-first", **kwargs)

    assert first["simulation_candidates"] == [
        first["factors"][0]["candidate_id"]
    ], [
        (factor["promotion_blocks"], factor["validation"])
        for factor in first["factors"]
    ]
    assert first["active_candidates"] == []
    assert first["final_holdout"]["status"] == "evaluated"
    assert first["factors"][0]["final_holdout"]["icir"] > 0
    assert first["fdr"]["n_tests"] == 2
    assert first["fdr"]["p_value_scope"] == "unified_search_window"
    assert first["factors"][0]["trial_id"]
    assert (tmp_path / "holdout-first.json").is_file()
    with pytest.raises(HoldoutContaminationError, match="already accessed"):
        runner.run(panel, forward, run_id="holdout-second", **kwargs)


def test_mcts_expression_only_candidate_is_rematerialized_for_holdout(
    monkeypatch, tmp_path, gated_runner,
):
    panel, forward = _trending_panel()
    expression = "ts_mean(close, 20) * -1.0"

    def fake_run_all(self, **_kwargs):
        self.results = {"mcts": {"trial_ledger": _ledger("mcts", expression)}}
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    def fake_best(_self, top_k=20):
        assert top_k == 20
        return [{
            "method": "mcts",
            "expression": expression,
            "formula": expression,
            "score": 1.0,
            "diagnostics": {},
            "factor_panel": None,
        }]

    monkeypatch.setattr(EnsembleFactorMiner, "get_best_factors", fake_best)
    monkeypatch.setattr(
        research_runner,
        "evaluate_panel_validation",
        lambda *_args, **_kwargs: {
            "metric": "panel_rank_ic",
            "turnover_objective": "minimize",
            "is": {"n_periods": 72},
            "oos": {
                "icir": 2.0, "p_value": 0.001, "n_periods": 24, "status": "ok"
            },
            "purged_cv": {"n_folds": 3, "mean_test_icir": 1.0},
        },
    )
    materialized = []

    def capture_holdout(factor, returns):
        materialized.append((factor.copy(), returns.copy()))
        return {"icir": 1.0, "ic_mean": 0.2, "n_periods": len(returns)}

    monkeypatch.setattr(
        research_runner, "evaluate_final_panel_metrics", capture_holdout
    )

    runner, research_plan = gated_runner
    result = runner.run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=11,
        research_plan=research_plan,
    )

    assert result["simulation_candidates"] == [
        result["factors"][0]["candidate_id"]
    ]
    assert len(materialized) == 1
    holdout_factor, holdout_returns = materialized[0]
    assert holdout_factor.iloc[0].notna().all()
    expected = research_runner.UnifiedEvaluator(panel, forward).evaluate_expression(
        expression
    ).iloc[96:]
    pd.testing.assert_frame_equal(holdout_factor, expected)
    pd.testing.assert_frame_equal(holdout_returns, forward.iloc[96:])
    record = json.loads(
        (tmp_path / f"{result['run_id']}.results.json").read_text(encoding="utf-8")
    )
    assert record["run_id"] == result["run_id"]
    assert record["replay"]["params"]["methods"] == ["mcts"]
    assert record["replay"]["inputs"]["data_fingerprint"] == (
        result["data_provenance"]["data_fingerprint"]
    )
    assert record["candidates"][0]["expression"] == expression
    assert "factor_panel" not in record["candidates"][0]
    assert "factor_builder" not in record["candidates"][0]


def test_final_holdout_purges_development_forward_labels(monkeypatch, tmp_path):
    panel, forward, _ = _panel()
    original_forward = forward.copy()
    captured = {}

    def fake_pipeline(_raw_panel, forward_returns, **_kwargs):
        captured["development_returns"] = forward_returns.copy()
        return {
            "factors": [],
            "trial_ledger": {"coverage_status": "complete", "n_trials": 0},
            "warnings": [],
        }

    monkeypatch.setattr(
        research_runner, "run_advanced_factor_mining", fake_pipeline
    )

    result = FactorResearchRunner(run_dir=tmp_path).run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        forward_days=3,
        save_results=False,
    )

    search = captured["development_returns"]
    pd.testing.assert_frame_equal(forward, original_forward)
    pd.testing.assert_frame_equal(search.iloc[:-3], forward.iloc[:51])
    assert len(search) == 54
    assert search.iloc[-3:].isna().all().all()
    assert result["final_holdout"]["boundary_purged_labels"] == 3
    assert result["final_holdout"]["search_boundary_purged_labels"] == 3
    assert result["final_holdout"]["forward_days"] == 3
    assert result["data_provenance"]["search_periods"] == 54
    manifest = json.loads(
        (tmp_path / f"{result['run_id']}.json").read_text(encoding="utf-8")
    )
    assert manifest["params"]["forward_days"] == 3


def test_mixed_holdout_eligibility_does_not_compare_factor_panels(
    monkeypatch, gated_runner,
):
    panel, forward = _trending_panel()
    _install_negative_close_candidates(monkeypatch)
    validation_calls = 0

    def mixed_validation(*_args, **_kwargs):
        nonlocal validation_calls
        validation_calls += 1
        eligible = validation_calls == 1
        return {
            "metric": "panel_rank_ic",
            "turnover_objective": "minimize",
            "is": {"n_periods": 72 if eligible else 0},
            "oos": {
                "icir": 2.0 if eligible else 0.0,
                "p_value": 0.001,
                "n_periods": 24 if eligible else 0,
                "status": "ok" if eligible else "insufficient",
            },
            "purged_cv": {"n_folds": 3, "mean_test_icir": 1.0},
        }

    monkeypatch.setattr(
        research_runner, "evaluate_panel_validation", mixed_validation
    )
    runner, research_plan = gated_runner
    result = runner.run(
        panel,
        forward,
        methods=["gp", "mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=17,
        research_plan=research_plan,
    )

    by_method = {factor["method"]: factor for factor in result["factors"]}
    assert by_method["gp"]["promotion_status"] == "simulation_eligible"
    assert by_method["mcts"]["promotion_status"] == "research_only"
    assert "not_eligible_for_holdout" in by_method["mcts"]["promotion_blocks"]
    assert by_method["mcts"].get("final_holdout") is None
    assert result["simulation_candidates"] == [
        by_method["gp"]["candidate_id"]
    ]


def test_insufficient_oos_never_opens_final_holdout(monkeypatch, tmp_path):
    panel, forward = _trending_panel(n_dates=90)
    _install_negative_close_candidates(monkeypatch)

    result = FactorResearchRunner(run_dir=tmp_path).run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=17,
    )

    factor = result["factors"][0]
    assert factor["validation"]["oos"]["status"] == "insufficient"
    assert "oos_periods_insufficient" in factor["promotion_blocks"]
    assert result["simulation_candidates"] == []
    assert result["final_holdout"]["status"] == "no_eligible_candidate"
    assert not (tmp_path / "holdouts").exists()


def test_zero_period_holdout_cannot_be_simulation_eligible(
    monkeypatch, gated_runner,
):
    panel, forward = _trending_panel()
    _install_negative_close_candidates(monkeypatch)
    monkeypatch.setattr(
        research_runner,
        "evaluate_final_panel_metrics",
        lambda *_args: {"icir": 100.0, "n_periods": 0},
    )

    runner, research_plan = gated_runner
    result = runner.run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=17,
        research_plan=research_plan,
    )

    factor = result["factors"][0]
    assert "holdout_periods_insufficient" in factor["promotion_blocks"]
    assert factor["promotion_status"] == "research_only"
    assert result["simulation_candidates"] == []


@pytest.mark.parametrize(
    ("ledger_kind", "expected_block"),
    [
        ("missing", "candidate_trial_missing"),
        ("ambiguous", "candidate_trial_ambiguous"),
        ("empty", "incomplete_trial_ledger"),
    ],
)
def test_candidate_without_unique_successful_trial_never_consumes_holdout(
    monkeypatch, tmp_path, ledger_kind, expected_block
):
    panel, forward = _trending_panel()
    expression = "close * -1.0"

    def trial(trial_id, trial_expression=expression):
        return {
            "trial_id": trial_id,
            "expression": trial_expression,
            "parameters": {},
            "sources": ["mcts"],
            "evaluation_count": 1,
            "p_value": 0.001,
            "status": "ok",
        }

    trials = {
        "missing": [trial("other", "volume")],
        "ambiguous": [trial("first"), trial("second")],
        "empty": [],
    }[ledger_kind]
    ledger = {
        "coverage_status": "complete",
        "n_trials": len(trials),
        "n_evaluations": len(trials),
        "trials": trials,
    }

    def fake_pipeline(*_args, **_kwargs):
        return {
            "factors": [{
                "method": "mcts",
                "expression": expression,
                "formula": expression,
                "score": 1.0,
                "diagnostics": {},
                "factor_builder": lambda raw: raw["close"] * -1.0,
            }],
            "trial_ledger": ledger,
            "warnings": [],
        }

    monkeypatch.setattr(
        research_runner, "run_advanced_factor_mining", fake_pipeline
    )
    result = FactorResearchRunner(run_dir=tmp_path).run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=17,
    )

    factor = result["factors"][0]
    assert expected_block in factor["promotion_blocks"]
    assert "not_eligible_for_holdout" in factor["promotion_blocks"]
    assert result["simulation_candidates"] == []
    assert result["final_holdout"]["status"] == "no_eligible_candidate"
    assert not (tmp_path / "holdouts").exists()


def test_validation_cv_purge_tracks_forward_horizon():
    panel, forward = _trending_panel()
    factor = panel["close"] * -1.0

    one_day = evaluate_panel_validation(
        factor, forward, validation_ratio=0.25, cv_folds=3, forward_days=1
    )
    three_day = evaluate_panel_validation(
        factor, forward, validation_ratio=0.25, cv_folds=3, forward_days=3
    )

    assert three_day["purged_cv"]["purge_periods"] == 3
    assert three_day["purged_cv"]["n_folds"] == 3
    train_sizes_one = [
        fold["train_size"] for fold in one_day["purged_cv"]["fold_results"]
    ]
    train_sizes_three = [
        fold["train_size"] for fold in three_day["purged_cv"]["fold_results"]
    ]
    assert len(train_sizes_three) == len(train_sizes_one)
    assert all(
        three <= one
        for one, three in zip(train_sizes_one, train_sizes_three, strict=True)
    )
    assert any(
        three < one
        for one, three in zip(train_sizes_one, train_sizes_three, strict=True)
    )


def test_run_id_cannot_overwrite_and_replay_is_read_only(monkeypatch, tmp_path):
    panel, forward = _trending_panel()
    _install_negative_close_candidates(monkeypatch)

    class StubProposer:
        config = ProposalConfig(model="stub-config", max_seed=1)
        last_error = None

        def propose(self):
            return [FactorProposal("volume * -1.0", source="fallback")]

    monkeypatch.setattr(advanced_pipeline, "_auto_propose_enabled", lambda: True)
    monkeypatch.setattr(
        advanced_pipeline,
        "screen_proposals",
        lambda proposals, *_args, **_kwargs: list(proposals),
    )
    runner = FactorResearchRunner(run_dir=tmp_path)
    kwargs = {
        "methods": ["gp"],
        "holdout_fraction": 0.0,
        "save_results": False,
        "cv_folds": 3,
        "seed": 23,
        "run_id": "read-only-replay",
        "proposer": StubProposer(),
        "proposal_config": ProposalConfig(model="explicit-config", max_seed=1),
    }
    result = runner.run(panel, forward, **kwargs)
    manifest_path = tmp_path / "read-only-replay.json"
    record_path = tmp_path / "read-only-replay.results.json"
    original_manifest = manifest_path.read_bytes()
    original_record = record_path.read_bytes()
    manifest = json.loads(original_manifest)

    assert manifest["params"]["gp_seed_expressions"] == ["volume * -1.0"]
    assert manifest["params"]["proposal_config"]["model"] == "explicit-config"
    assert "StubProposer" in manifest["params"]["proposer_type"]
    record = json.loads(original_record)
    assert record["proposal_hypotheses"][0]["source"] == "fallback"
    fallback_trial = next(
        trial for trial in record["trial_ledger"]["trials"]
        if "fallback" in trial["sources"]
    )
    assert fallback_trial["n_periods"] > 0

    def unexpected_search(*_args, **_kwargs):
        raise AssertionError("an existing run ID must stop before search")

    monkeypatch.setattr(
        research_runner, "run_advanced_factor_mining", unexpected_search
    )
    with pytest.raises(FileExistsError, match="already exists"):
        runner.run(panel, forward, **kwargs)
    assert manifest_path.read_bytes() == original_manifest
    assert record_path.read_bytes() == original_record

    def unexpected_holdout(*_args, **_kwargs):
        raise AssertionError("read-only replay must not consume a holdout")

    monkeypatch.setattr(
        research_runner.FinalHoldoutGuard, "evaluate_once", unexpected_holdout
    )
    replayed = runner.replay("read-only-replay")
    assert replayed["replay_status"] == "read_only_verified"
    assert replayed["integrity_status"] == "sha256_verified"
    assert replayed["candidates"][0]["validation"] == (
        result["factors"][0]["validation"]
    )
    assert replayed["simulation_candidates"] == []

    record["candidates"][0]["validation"]["oos"]["icir"] = 999.0
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        runner.replay("read-only-replay")


def test_legacy_advanced_persistence_is_explicitly_research_only(monkeypatch, tmp_path):
    stored = []
    monkeypatch.setattr(
        advanced_pipeline,
        "store_factor",
        lambda *args, **kwargs: stored.append((args, kwargs)),
    )
    saved = advanced_pipeline._persist_best_factors(
        [{
            "method": "gp",
            "expression": "close",
            "formula": "close",
            "score": 1.0,
            "diagnostics": {},
            "factor_panel": pd.DataFrame({"S0": [1.0, 2.0]}),
            "fdr_rejected": True,
        }],
        tmp_path,
    )

    assert saved == 1
    args, kwargs = stored[0]
    assert args[0] == "research_advanced"
    assert kwargs["meta"]["research_only"] is True
    assert kwargs["meta"]["promotion_status"] == "research_only"
