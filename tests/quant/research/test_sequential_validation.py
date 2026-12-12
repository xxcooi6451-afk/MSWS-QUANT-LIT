"""Cross-run sequential promotion and alpha-budget contracts."""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from quant.research.global_ledger import (
    GlobalResearchLedger,
    LedgerConflictError,
    LedgerIntegrityError,
)
from quant.research.sequential import SequentialValidationGate

DECLARATION = {
    "research_program": "daily-alpha-v1",
    "economic_hypothesis_group": "short-term-reversal",
    "universe": "test-universe-v1",
    "target": "forward_returns",
    "horizon": 1,
    "declared_family_version": "2026-11-25.v1",
}


@pytest.fixture()
def ledger(tmp_path):
    store = GlobalResearchLedger(tmp_path / "sequential.db")
    yield store
    store.close()


@pytest.fixture()
def gate(ledger):
    return SequentialValidationGate(ledger)


def _record(
    ledger,
    evaluation: str,
    *,
    run_id: str = "run-a",
    p_value: float = 0.01,
    data_fingerprint: str | None = None,
    status: str = "ok",
    trial_family: str = "display-name",
):
    return ledger.record_evaluation(
        expression=f"close * {evaluation}",
        parameters={},
        trial_family=trial_family,
        family_declaration=DECLARATION,
        run_id=run_id,
        source="gp",
        data_fingerprint=data_fingerprint or f"panel-{evaluation}",
        code_version="test-code",
        metrics={"p_value": p_value},
        status=status,
    )


def _declare(gate, *, name="display-name", alpha=0.05, max_tests=2):
    return gate.declare_family(
        name,
        DECLARATION,
        alpha=alpha,
        max_tests=max_tests,
    )


def test_linear_alpha_spending_is_closed_form_and_replayable(gate, ledger):
    plan = _declare(gate)
    first = _record(ledger, "first", p_value=0.02)
    second = _record(ledger, "second", p_value=0.03)

    accepted = gate.evaluate(
        evaluation_id=first["evaluation_id"], run_id="run-a", p_value=0.02,
    )
    rejected = gate.evaluate(
        evaluation_id=second["evaluation_id"], run_id="run-a", p_value=0.03,
    )
    replayed = gate.evaluate(
        evaluation_id=first["evaluation_id"], run_id="another-run", p_value=0.02,
    )

    assert accepted["passed"] is True
    assert accepted["look_index"] == 1
    assert accepted["alpha_allocation"] == pytest.approx(0.025)
    assert accepted["alpha_spent_after"] == pytest.approx(0.025)
    assert rejected["passed"] is False
    assert rejected["look_index"] == 2
    assert rejected["alpha_spent_after"] == pytest.approx(0.05)
    assert replayed == accepted

    replay = gate.replay(plan["family_id"])
    assert replay["algorithm"] == "linear_bonferroni_v1"
    assert replay["alpha_spent"] == pytest.approx(0.05)
    assert replay["n_decisions"] == 2


def test_budget_exhaustion_is_permanent_and_recorded(gate, ledger):
    _declare(gate, max_tests=1)
    first = _record(ledger, "first", p_value=0.001)
    extra = _record(ledger, "extra", p_value=0.001)

    assert gate.evaluate(
        evaluation_id=first["evaluation_id"], run_id="run-a", p_value=0.001,
    )["passed"] is True
    exhausted = gate.evaluate(
        evaluation_id=extra["evaluation_id"], run_id="run-a", p_value=0.001,
    )

    assert exhausted["passed"] is False
    assert exhausted["status"] == "budget_exhausted"
    assert exhausted["look_index"] == 2
    assert exhausted["alpha_allocation"] == 0.0
    assert exhausted["alpha_spent_after"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "p_value",
    [float("nan"), float("inf"), -float("inf"), None, -0.01, 1.01],
)
def test_invalid_p_value_fails_closed_and_consumes_one_look(
    gate, ledger, p_value,
):
    _declare(gate)
    evaluation = _record(ledger, "invalid", p_value=1.0)

    decision = gate.evaluate(
        evaluation_id=evaluation["evaluation_id"],
        run_id="run-a",
        p_value=p_value,
    )

    assert decision["passed"] is False
    assert decision["status"] == "invalid_p_value"
    assert decision["look_index"] == 1
    assert decision["alpha_spent_after"] == pytest.approx(0.025)


def test_run_id_and_display_name_cannot_reset_family_history(gate, ledger):
    original = _declare(gate)
    renamed = _declare(gate, name="a-new-display-name")
    first = _record(ledger, "first", p_value=0.02)
    second = _record(
        ledger,
        "second",
        run_id="run-b",
        p_value=0.03,
        trial_family="a-new-display-name",
    )

    assert renamed["family_id"] == original["family_id"]
    accepted = gate.evaluate(
        evaluation_id=first["evaluation_id"], run_id="run-a", p_value=0.02,
    )
    repeated = gate.evaluate(
        evaluation_id=first["evaluation_id"], run_id="run-b", p_value=0.02,
    )
    continued = gate.evaluate(
        evaluation_id=second["evaluation_id"], run_id="run-b", p_value=0.03,
    )

    assert repeated == accepted
    assert continued["look_index"] == 2
    assert continued["alpha_spent_after"] == pytest.approx(0.05)
    assert gate.replay(original["family_id"])["n_decisions"] == 2


def test_new_data_window_is_a_new_look_for_the_same_candidate(gate, ledger):
    _declare(gate)
    first = _record(
        ledger, "shared", run_id="run-a", data_fingerprint="panel-a", p_value=0.02,
    )
    second = _record(
        ledger, "shared", run_id="run-b", data_fingerprint="panel-b", p_value=0.02,
    )

    assert first["candidate_id"] == second["candidate_id"]
    assert first["evaluation_id"] != second["evaluation_id"]
    first_decision = gate.evaluate(
        evaluation_id=first["evaluation_id"], run_id="run-a", p_value=0.02,
    )
    second_decision = gate.evaluate(
        evaluation_id=second["evaluation_id"], run_id="run-b", p_value=0.02,
    )

    assert first_decision["look_index"] == 1
    assert second_decision["look_index"] == 2
    assert second_decision["alpha_spent_after"] == pytest.approx(0.05)


def test_changed_declaration_or_budget_cannot_overwrite_plan(gate):
    _declare(gate)
    with pytest.raises(LedgerConflictError, match="sequential family plan"):
        gate.declare_family(
            "display-name",
            {**DECLARATION, "cost_model": "changed-after-registration"},
            alpha=0.05,
            max_tests=2,
        )
    with pytest.raises(LedgerConflictError, match="sequential family plan"):
        _declare(gate, alpha=0.1)
    with pytest.raises(LedgerConflictError, match="sequential family plan"):
        _declare(gate, max_tests=3)


def test_new_family_version_does_not_rewrite_prior_history(gate, ledger):
    original = _declare(gate)
    evaluation = _record(ledger, "first", p_value=0.02)
    gate.evaluate(
        evaluation_id=evaluation["evaluation_id"], run_id="run-a", p_value=0.02,
    )

    versioned = gate.declare_family(
        "display-name",
        {**DECLARATION, "declared_family_version": "2026-11-25.v2"},
    )

    assert versioned["family_id"] != original["family_id"]
    assert gate.replay(original["family_id"])["n_decisions"] == 1
    assert gate.replay(original["family_id"])["alpha_spent"] == pytest.approx(0.025)
    assert gate.replay(versioned["family_id"])["n_decisions"] == 0


def test_family_cannot_be_declared_after_its_first_evaluation(gate, ledger):
    evaluation = _record(ledger, "too-early")

    with pytest.raises(LedgerConflictError, match="before evaluations"):
        _declare(gate)
    assert gate.ledger.get_evaluation(evaluation["evaluation_id"])


@pytest.mark.parametrize("algorithm", ["online_fdr", "e_value", "unknown"])
def test_unvalidated_sequential_algorithms_are_rejected(gate, algorithm):
    with pytest.raises(ValueError, match="alpha-spending algorithm"):
        gate.declare_family(
            "display-name", DECLARATION, algorithm=algorithm,
        )


@pytest.mark.parametrize("max_tests", [1.5, "2.5", True, 0, -1])
def test_invalid_budget_configuration_is_rejected(gate, max_tests):
    with pytest.raises(ValueError, match="max_tests"):
        gate.declare_family(
            "display-name", DECLARATION, max_tests=max_tests,
        )


def test_evaluation_metrics_must_match_the_sequential_test(gate, ledger):
    _declare(gate)
    evaluation = _record(ledger, "first", p_value=0.01)

    with pytest.raises(LedgerConflictError, match="p_value"):
        gate.evaluate(
            evaluation_id=evaluation["evaluation_id"],
            run_id="run-a",
            p_value=0.001,
        )
    assert gate.replay(evaluation["family_id"])["n_decisions"] == 0


def test_legacy_and_failed_evaluations_cannot_pass(gate, ledger):
    _declare(gate)
    legacy = ledger.import_legacy(
        expression="legacy",
        parameters={},
        trial_family="display-name",
        family_declaration=DECLARATION,
        run_id="legacy-run",
        source="archive",
        data_fingerprint="legacy-panel",
        code_version="unknown",
        metrics={"p_value": 0.001},
        status="passed",
    )
    failed = _record(ledger, "failed", p_value=0.001, status="error")

    legacy_decision = gate.evaluate(
        evaluation_id=legacy["evaluation_id"], run_id="legacy-run", p_value=0.001,
    )
    failed_decision = gate.evaluate(
        evaluation_id=failed["evaluation_id"], run_id="run-a", p_value=0.001,
    )

    assert legacy_decision["passed"] is False
    assert legacy_decision["status"] == "legacy_unverified"
    assert failed_decision["passed"] is False
    assert failed_decision["status"] == "evaluation_not_ok"


@pytest.mark.parametrize(
    "table",
    ["research_sequential_family_plans", "research_sequential_decisions"],
)
def test_sequential_tables_are_append_only(gate, ledger, table):
    _declare(gate)
    evaluation = _record(ledger, "first")
    gate.evaluate(
        evaluation_id=evaluation["evaluation_id"], run_id="run-a", p_value=0.01,
    )

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        ledger._get_conn().execute(  # noqa: S608
            f"UPDATE {table} SET semantic_hash = 'tampered'",
        )
    ledger._get_conn().rollback()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        ledger._get_conn().execute(f"DELETE FROM {table}")  # noqa: S608
    ledger._get_conn().rollback()


def test_sequential_replay_detects_tampering(gate, ledger):
    plan = _declare(gate)
    evaluation = _record(ledger, "first")
    gate.evaluate(
        evaluation_id=evaluation["evaluation_id"], run_id="run-a", p_value=0.01,
    )
    conn = ledger._get_conn()
    conn.execute("DROP TRIGGER research_sequential_decisions_no_update")
    conn.execute(
        "UPDATE research_sequential_decisions SET p_value = 0.9",
    )
    conn.commit()

    with pytest.raises(LedgerIntegrityError, match="semantic hash"):
        gate.replay(plan["family_id"])


def _trending_panel(n_dates=120):
    rng = np.random.default_rng(103)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    assets = [f"S{index:02d}" for index in range(12)]
    days = np.arange(n_dates, dtype=float)[:, None]
    asset_offset = np.arange(len(assets), dtype=float)[None, :]
    close = pd.DataFrame(
        10.0 + 5.0 * asset_offset + 0.1 * days
        + rng.normal(0, 0.02, (n_dates, len(assets))),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.2, (n_dates, len(assets))),
        index=dates,
        columns=assets,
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
    return panel, close.pct_change().shift(-1)


def _install_negative_close_candidate(monkeypatch):
    from quant.services.advanced_mining.ensemble import EnsembleFactorMiner

    expression = "close * -1.0"

    def fake_run_all(self, **_kwargs):
        self.results = {
            "mcts": {
                "trial_ledger": {
                    "trial_family": "display-name",
                    "n_trials": 2,
                    "n_evaluations": 2,
                    "trials": [
                        {
                            "expression": candidate,
                            "parameters": {},
                            "evaluation_count": 1,
                            "p_value": 0.01,
                            "status": "ok",
                        }
                        for candidate in (expression, "unused")
                    ],
                },
            },
        }
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    monkeypatch.setattr(
        EnsembleFactorMiner,
        "get_best_factors",
        lambda _self, **_kwargs: [{
            "method": "mcts",
            "expression": expression,
            "formula": expression,
            "score": 1.0,
            "diagnostics": {"p_value": 0.001},
            "factor_panel": None,
            "factor_builder": lambda panel: panel["close"] * -1.0,
            "sequential_validation": {"passed": True, "status": "accepted"},
        }],
    )


def test_runner_requires_global_and_sequential_gates_before_holdout(
    monkeypatch, tmp_path,
):
    from quant.factors.mining.research_runner import FactorResearchRunner

    panel, forward = _trending_panel()
    _install_negative_close_candidate(monkeypatch)
    result = FactorResearchRunner(run_dir=tmp_path / "ungated").run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=17,
    )

    assert result["simulation_candidates"] == []
    assert result["final_holdout"]["status"] == "no_eligible_candidate"
    assert "sequential_validation_required" in (
        result["factors"][0]["promotion_blocks"]
    )
    assert not (tmp_path / "ungated" / "holdouts").exists()


def test_runner_ingests_then_passes_sequential_gate_before_holdout(
    monkeypatch, tmp_path, ledger,
):
    from quant.factors.mining.research_runner import FactorResearchRunner

    panel, forward = _trending_panel()
    _install_negative_close_candidate(monkeypatch)
    gate = SequentialValidationGate(ledger)
    runner = FactorResearchRunner(
        run_dir=tmp_path / "gated", sequential_gate=gate,
    )
    result = runner.run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=17,
        research_plan={**DECLARATION, "alpha": 0.05, "max_tests": 10},
    )

    factor = result["factors"][0]
    assert result["simulation_candidates"] == [factor["candidate_id"]]
    assert factor["sequential_validation"]["passed"] is True
    assert factor["sequential_validation"]["look_index"] == 1
    assert result["final_holdout"]["status"] == "evaluated"
    assert result["global_ledger"]["n_trials"] == 2
    assert len(ledger.list_evaluations(run_id=result["run_id"])) == 2
    replayed = runner.replay(result["run_id"])
    assert replayed["sequential_validation"]["n_decisions"] == 1
    assert replayed["simulation_candidates"] == result["simulation_candidates"]
    assert "legacy_unverified" not in replayed


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_tests", 1.5), ("max_tests", True), ("horizon", 1.5)],
)
def test_runner_does_not_coerce_invalid_sequential_configuration(
    monkeypatch, tmp_path, ledger, field, value,
):
    from quant.factors.mining.research_runner import FactorResearchRunner

    panel, forward = _trending_panel()
    research_plan = {**DECLARATION, "alpha": 0.05, "max_tests": 10, field: value}
    runner = FactorResearchRunner(
        run_dir=tmp_path / "invalid-plan",
        sequential_gate=SequentialValidationGate(ledger),
    )

    def unexpected_search(*_args, **_kwargs):
        raise AssertionError("invalid plans must stop before search")

    monkeypatch.setattr(
        "quant.factors.mining.research_runner.run_advanced_factor_mining",
        unexpected_search,
    )
    with pytest.raises(ValueError, match=field):
        runner.run(
            panel,
            forward,
            methods=["mcts"],
            holdout_fraction=0.2,
            research_plan=research_plan,
        )
    assert not (tmp_path / "invalid-plan" / "holdouts").exists()


def test_runner_sequential_failure_is_research_only_and_skips_holdout(
    monkeypatch, tmp_path, ledger,
):
    from quant.factors.mining.research_runner import FactorResearchRunner

    panel, forward = _trending_panel()
    _install_negative_close_candidate(monkeypatch)
    gate = SequentialValidationGate(ledger)

    def statistical_failure(*_args, **_kwargs):
        raise RuntimeError("statistical backend unavailable")

    monkeypatch.setattr(gate, "evaluate", statistical_failure)
    result = FactorResearchRunner(
        run_dir=tmp_path / "failed-gate", sequential_gate=gate,
    ).run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=17,
        research_plan={**DECLARATION, "alpha": 0.05, "max_tests": 10},
    )

    factor = result["factors"][0]
    assert factor["promotion_status"] == "research_only"
    assert factor["sequential_validation"]["passed"] is False
    assert factor["sequential_validation"]["status"] == "error"
    assert "sequential_validation_error" in factor["promotion_blocks"]
    assert result["simulation_candidates"] == []
    assert result["final_holdout"]["status"] == "no_eligible_candidate"
    assert not (tmp_path / "failed-gate" / "holdouts").exists()


def test_sequential_flag_uses_an_owned_global_ledger(monkeypatch, tmp_path):
    from quant.config.feature_flags import FLAG_REGISTRY
    from quant.factors.mining.research_runner import FactorResearchRunner

    assert FLAG_REGISTRY["research.sequential_validation"].default is False
    monkeypatch.setenv("VIBE_FLAG_RESEARCH_SEQUENTIAL_VALIDATION", "1")
    panel, forward = _trending_panel()
    _install_negative_close_candidate(monkeypatch)
    result = FactorResearchRunner(run_dir=tmp_path / "flagged").run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.0,
        save_results=False,
        cv_folds=3,
        research_plan={**DECLARATION, "alpha": 0.05, "max_tests": 10},
    )

    assert result["global_ledger"]["n_trials"] == 2
    assert result["sequential_validation"]["status"] == "evaluated"
    assert result["sequential_validation"]["n_decisions"] == 0
    store = GlobalResearchLedger(result["global_ledger"]["database"])
    try:
        replay = store.replay(trial_family="daily-alpha-v1")
        assert len(replay) == 2
    finally:
        store.close()


@pytest.mark.parametrize(
    ("status", "simulation_ids", "active_ids"),
    [
        ("simulation_eligible", ["candidate-1"], []),
        ("active", [], ["candidate-1"]),
    ],
)
def test_legacy_run_replay_downgrades_unverified_simulation(
    tmp_path, status, simulation_ids, active_ids,
):
    from quant.common.reproducibility import build_manifest, save_manifest
    from quant.factors.mining.research_runner import (
        FactorResearchRunner,
        _run_record_digest,
    )

    runner = FactorResearchRunner(run_dir=tmp_path)
    manifest = build_manifest(
        "factor_research_runner",
        seed=1,
        params={"methods": ["mcts"]},
        run_id="legacy-run",
    )
    save_manifest(manifest, tmp_path / "legacy-run.json")
    candidate = {
        "candidate_id": "candidate-1",
        "trial_id": "trial-1",
        "promotion_status": status,
        "promotion_blocks": [],
    }
    record = {
        "status": "complete",
        "run_id": "legacy-run",
        "replay": {
            "seed": manifest.seed,
            "inputs": manifest.inputs,
            "params": manifest.params,
        },
        "run_manifest": {"fingerprint": manifest.fingerprint},
        "trial_ledger": {
            "coverage_status": "complete",
            "n_trials": 1,
            "n_evaluations": 1,
            "trials": [{
                "trial_id": "trial-1",
                "sources": ["mcts"],
                "evaluation_count": 1,
            }],
        },
        "candidates": [candidate],
        "simulation_candidates": simulation_ids,
        "active_candidates": active_ids,
    }
    record["integrity"] = {
        "algorithm": "sha256",
        "digest": _run_record_digest(record),
    }
    (tmp_path / "legacy-run.results.json").write_text(
        json.dumps(record), encoding="utf-8",
    )

    replayed = runner.replay("legacy-run")

    assert replayed["legacy_unverified"] is True
    assert replayed["simulation_candidates"] == []
    assert replayed["active_candidates"] == []
    assert replayed["factors"][0]["promotion_status"] == "research_only"
    assert "legacy_sequential_unverified" in (
        replayed["factors"][0]["promotion_blocks"]
    )


@pytest.mark.parametrize(
    "forged_field",
    [
        None,
        "run_id",
        "family_id",
        "decision_id",
        "evaluation_id",
        "algorithm",
        "status",
    ],
)
def test_run_replay_rejects_forged_sequential_receipt_links(
    tmp_path, forged_field,
):
    from quant.common.reproducibility import build_manifest, save_manifest
    from quant.factors.mining.research_runner import (
        FactorResearchRunner,
        _run_record_digest,
    )

    runner = FactorResearchRunner(run_dir=tmp_path)
    manifest = build_manifest(
        "factor_research_runner",
        seed=1,
        params={"methods": ["mcts"]},
        run_id="legacy-run",
    )
    save_manifest(manifest, tmp_path / "legacy-run.json")
    decision = {
        "passed": True,
        "status": "accepted",
        "algorithm": "linear_bonferroni_v1",
        "run_id": "legacy-run",
        "family_id": "family-1",
        "decision_id": "decision-1",
        "evaluation_id": "evaluation-1",
    }
    if forged_field is not None:
        decision[forged_field] = {
            "run_id": "another-run",
            "family_id": "another-family",
            "decision_id": "another-decision",
            "evaluation_id": "another-evaluation",
            "algorithm": "online_fdr",
            "status": "rejected",
        }[forged_field]
    candidate = {
        "candidate_id": "candidate-1",
        "trial_id": "trial-1",
        "promotion_status": "simulation_eligible",
        "promotion_blocks": [],
        "sequential_validation": decision,
    }
    record = {
        "status": "complete",
        "run_id": "legacy-run",
        "replay": {
            "seed": manifest.seed,
            "inputs": manifest.inputs,
            "params": manifest.params,
        },
        "run_manifest": {"fingerprint": manifest.fingerprint},
        "trial_ledger": {
            "coverage_status": "complete",
            "n_trials": 1,
            "n_evaluations": 1,
            "trials": [{
                "trial_id": "trial-1",
                "sources": ["mcts"],
                "evaluation_count": 1,
            }],
        },
        "candidates": [candidate],
        "simulation_candidates": ["candidate-1"],
        "active_candidates": [],
        "global_ledger": {
            "run_id": "legacy-run",
            "family_id": "family-1",
            "evaluation_ids": ["evaluation-1"],
        },
        "sequential_validation": {
            "family_id": "family-1",
            "algorithm": "linear_bonferroni_v1",
            "decision_ids": ["decision-1"],
        },
    }
    record["integrity"] = {
        "algorithm": "sha256",
        "digest": _run_record_digest(record),
    }
    (tmp_path / "legacy-run.results.json").write_text(
        json.dumps(record), encoding="utf-8",
    )

    replayed = runner.replay("legacy-run")

    if forged_field is None:
        assert "legacy_unverified" not in replayed
        assert replayed["simulation_candidates"] == ["candidate-1"]
        assert replayed["factors"][0]["promotion_status"] == (
            "simulation_eligible"
        )
        return
    assert replayed["legacy_unverified"] is True
    assert replayed["simulation_candidates"] == []
    assert replayed["factors"][0]["promotion_status"] == "research_only"
    assert "legacy_sequential_unverified" in (
        replayed["factors"][0]["promotion_blocks"]
    )


def test_feature_flag_uses_persistent_gate_without_object_injection(
    monkeypatch, tmp_path,
):
    from quant.config.feature_flags import FLAG_REGISTRY
    from quant.factors.mining.research_runner import FactorResearchRunner

    assert FLAG_REGISTRY["research.sequential_validation"].default is False
    monkeypatch.setenv("VIBE_FLAG_RESEARCH_SEQUENTIAL_VALIDATION", "1")
    panel, forward = _trending_panel()
    _install_negative_close_candidate(monkeypatch)
    result = FactorResearchRunner(run_dir=tmp_path / "flagged").run(
        panel,
        forward,
        methods=["mcts"],
        holdout_fraction=0.2,
        save_results=False,
        cv_folds=3,
        seed=17,
        research_plan={**DECLARATION, "alpha": 0.05, "max_tests": 10},
    )

    assert result["factors"][0]["sequential_validation"]["passed"] is True
    assert result["simulation_candidates"] == [
        result["factors"][0]["candidate_id"],
    ]
    persisted = GlobalResearchLedger(result["global_ledger"]["database"])
    try:
        replay = SequentialValidationGate(persisted).replay(
            result["sequential_validation"]["family_id"],
        )
        assert replay["n_decisions"] == 1
        assert replay["alpha_spent"] == pytest.approx(0.005)
    finally:
        persisted.close()
