"""Cross-run research memory, identity and append-only replay contracts."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.common.reproducibility import TrialLedger
from quant.config.feature_flags import env_var_for
from quant.factors.mining import research_runner as runner_module
from quant.factors.mining.research_runner import FactorResearchRunner
from quant.research.global_ledger import (
    GlobalResearchLedger,
    LedgerConflictError,
    LedgerIntegrityError,
)


@pytest.fixture
def ledger(tmp_path: Path):
    instance = GlobalResearchLedger(tmp_path / "global-research.db")
    yield instance
    instance.close()


def _record(ledger: GlobalResearchLedger, run_id: str, **overrides):
    payload = {
        "expression": "(ts_mean_20 close)",
        "canonical": "(ts_mean close 20)",
        "ast_hash": "ast-close-20",
        "parameters": {"window": 20},
        "trial_family": "momentum-v1",
        "run_id": run_id,
        "source": "gp",
        "source_trial_id": "local-trial-1",
        "data_fingerprint": "panel-2024",
        "code_version": {"commit": "abc123", "quant": "1.0"},
        "evidence_snapshot_id": "evidence-2024",
        "metrics": {"p_value": 0.01, "n_periods": 40},
        "cost": {"elapsed_seconds": 1.5},
        "status": "ok",
    }
    payload.update(overrides)
    return ledger.record_evaluation(**payload)


def test_cross_run_identity_is_idempotent_and_new_windows_are_linked(ledger):
    first = _record(ledger, "run-a")
    repeated = _record(
        ledger,
        "run-b",
        source="bayes",
        cost={"elapsed_seconds": 2.0},
    )

    assert repeated["candidate_id"] == first["candidate_id"]
    assert repeated["evaluation_id"] == first["evaluation_id"]
    assert repeated["family_id"] == first["family_id"]
    assert len(ledger.list_evaluations()) == 1
    assert repeated["run_ids"] == ["run-a", "run-b"]
    assert repeated["sources"] == ["bayes", "gp"]
    assert repeated["evaluation_count"] == 2

    new_window = _record(ledger, "run-c", data_fingerprint="panel-2025")
    new_code = _record(
        ledger,
        "run-d",
        code_version={"commit": "def456", "quant": "1.0"},
    )
    new_parameters = _record(ledger, "run-e", parameters={"window": 10})
    new_protocol = _record(
        ledger,
        "run-f",
        validation_protocol={"name": "panel_rank_ic", "cv_folds": 5},
    )

    assert new_window["candidate_id"] == first["candidate_id"]
    assert new_window["evaluation_id"] != first["evaluation_id"]
    assert new_code["evaluation_id"] != first["evaluation_id"]
    assert new_parameters["candidate_id"] != first["candidate_id"]
    assert new_protocol["candidate_id"] == first["candidate_id"]
    assert new_protocol["evaluation_id"] != first["evaluation_id"]
    assert len(ledger.list_evaluations(candidate_id=first["candidate_id"])) == 4


def test_hypothesis_version_is_part_of_candidate_identity(ledger):
    first = _record(
        ledger,
        "run-a",
        hypothesis_id="hypothesis-reversal",
        hypothesis_version="v1",
    )
    repeated = _record(
        ledger,
        "run-b",
        hypothesis_id="hypothesis-reversal",
        hypothesis_version="v1",
    )
    revised = _record(
        ledger,
        "run-c",
        hypothesis_id="hypothesis-reversal",
        hypothesis_version="v2",
    )

    assert repeated["candidate_id"] == first["candidate_id"]
    assert repeated["evaluation_id"] == first["evaluation_id"]
    assert revised["candidate_id"] != first["candidate_id"]
    assert revised["evaluation_id"] != first["evaluation_id"]


def test_duplicate_identity_cannot_overwrite_metrics_or_family(ledger):
    original = _record(ledger, "run-a")

    with pytest.raises(LedgerConflictError, match="evaluation payload"):
        _record(ledger, "run-b", metrics={"p_value": 0.2})
    with pytest.raises(LedgerConflictError, match="evaluation payload"):
        _record(ledger, "run-c", trial_family="renamed-family")

    stored = ledger.get_evaluation(original["evaluation_id"])
    assert stored["metrics"]["p_value"] == 0.01
    assert stored["trial_family"] == "momentum-v1"


def test_run_specific_verdicts_share_evaluation_without_overwriting(ledger):
    first = _record(ledger, "run-a", status="ok")
    second = _record(ledger, "run-b", source="bayes", status="failed_fdr")

    assert second["evaluation_id"] == first["evaluation_id"]
    assert second["status"] == "mixed"
    assert second["statuses"] == ["failed_fdr", "ok"]
    assert second["observations"][0]["status"] == "ok"
    assert second["observations"][1]["status"] == "failed_fdr"
    assert len(ledger.list_evaluations(status="ok")) == 1
    assert len(ledger.list_evaluations(status="failed_fdr")) == 1


def test_equivalent_ast_spellings_share_candidate_without_rewriting_history(ledger):
    first = _record(ledger, "run-a")
    equivalent = _record(
        ledger,
        "run-b",
        expression="ts_mean(close, 20)",
        canonical="(ts_mean close 20)",
    )

    assert equivalent["candidate_id"] == first["candidate_id"]
    assert equivalent["evaluation_id"] == first["evaluation_id"]
    assert len(equivalent["observations"]) == 2
    assert equivalent["expression"] == first["expression"]


def test_all_negative_outcomes_and_costs_survive_trial_ledger_ingest(ledger):
    statuses = ["invalid", "error", "failed_fdr", "redundant", "decayed", "ok"]
    local = {
        "trial_family": "broad-search-v3",
        "coverage_status": "complete",
        "trials": [
            {
                "trial_id": f"local-{status}",
                "trial_index": index,
                "expression": f"expression-{status}",
                "parameters": {"variant": index},
                "sources": ["gp", "llm"],
                "evaluation_count": index + 1,
                "p_value": 0.01 * (index + 1),
                "status": status,
            }
            for index, status in enumerate(statuses)
        ],
    }

    receipt = ledger.ingest_trial_ledger(
        local,
        run_id="run-negative",
        data_fingerprint="panel-negative",
        code_version="commit-negative",
        evidence_snapshot_id="evidence-negative",
    )

    assert receipt["n_trials"] == len(statuses)
    assert receipt["n_evaluations"] == sum(range(1, len(statuses) + 1))
    rows = ledger.list_evaluations(run_id="run-negative")
    assert len(rows) == len(statuses)
    for status in statuses:
        matched = ledger.list_evaluations(status=status)
        assert len(matched) == 1
        assert matched[0]["run_ids"] == ["run-negative"]
        assert matched[0]["evidence_snapshot_id"] == "evidence-negative"
        assert matched[0]["code_version"] == "commit-negative"
        assert matched[0]["sources"] == ["gp", "llm"]
        assert matched[0]["observations"][0]["cost"]["evaluation_count"] >= 1


def test_legacy_import_is_permanently_unverified(ledger):
    imported = ledger.import_legacy(
        expression="legacy-close",
        parameters={},
        trial_family="legacy-import",
        run_id="legacy-run",
        source="archive",
        data_fingerprint="legacy-panel",
        code_version="unknown",
        status="passed",
        metrics={"p_value": 0.0001},
    )

    assert imported["status"] == "legacy_unverified"
    assert imported["legacy_unverified"] is True
    assert imported["legacy_status"] == "passed"
    assert ledger.list_evaluations(status="passed") == []
    assert len(ledger.list_evaluations(status="legacy_unverified")) == 1


@pytest.mark.parametrize(
    "table",
    [
        "research_candidates",
        "research_trial_families",
        "research_evaluations",
        "research_evaluation_observations",
    ],
)
def test_every_global_ledger_table_is_append_only(ledger, table):
    _record(ledger, "run-a")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        ledger._get_conn().execute(  # noqa: S608
            f"UPDATE {table} SET semantic_hash = 'tampered'",
        )
    ledger._get_conn().rollback()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        ledger._get_conn().execute(f"DELETE FROM {table}")  # noqa: S608
    ledger._get_conn().rollback()


def test_replay_filters_and_detects_tampering(ledger):
    first = _record(ledger, "run-a")
    _record(
        ledger,
        "run-b",
        expression="other",
        canonical=None,
        ast_hash=None,
        trial_family="other-family",
        evidence_snapshot_id="other-evidence",
    )

    by_ast = ledger.replay(ast_hash="ast-close-20")
    by_family = ledger.replay(trial_family="momentum-v1")
    by_evidence = ledger.replay(evidence_snapshot_id="evidence-2024")
    assert [row["evaluation_id"] for row in by_ast] == [first["evaluation_id"]]
    assert by_family == by_ast
    assert by_evidence == by_ast
    assert by_ast[0]["observations"][0]["source_trial_id"] == "local-trial-1"

    conn = ledger._get_conn()
    conn.execute("DROP TRIGGER research_evaluations_no_update")
    conn.execute(
        "UPDATE research_evaluations SET metrics_json = '{\"p_value\": 0.9}' "
        "WHERE evaluation_id = ?",
        (first["evaluation_id"],),
    )
    conn.commit()
    with pytest.raises(LedgerIntegrityError, match="semantic hash"):
        ledger.replay(ast_hash="ast-close-20")


def test_runner_ingests_every_trial_across_run_ids(monkeypatch, tmp_path):
    import numpy as np
    import pandas as pd

    from quant.common.reproducibility import TrialLedger
    from quant.config.feature_flags import FLAG_REGISTRY
    from quant.factors.mining.research_runner import FactorResearchRunner
    from quant.services.advanced_mining.ensemble import EnsembleFactorMiner

    def fake_run_all(self, **_kwargs):
        local = TrialLedger("advanced_mining")
        local.record("close", source="gp", p_value=0.01)
        local.record("volume", source="gp", p_value=0.8, status="redundant")
        self.results = {"gp": {"trial_ledger": local.to_dict()}}
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    monkeypatch.setattr(
        EnsembleFactorMiner,
        "get_best_factors",
        lambda _self, **_kwargs: [{
            "method": "gp",
            "expression": "close",
            "formula": "close",
            "score": 1.0,
            "diagnostics": {},
            "factor_panel": None,
        }],
    )
    rng = np.random.default_rng(81)
    dates = pd.bdate_range("2024-01-02", periods=80)
    assets = [f"S{index}" for index in range(5)]
    close = pd.DataFrame(
        100 + rng.normal(size=(80, 5)).cumsum(axis=0),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.3, (80, 5)), index=dates, columns=assets
    )
    panel = {
        "open": close * 0.999,
        "high": close * 1.001,
        "low": close * 0.998,
        "close": close,
        "volume": volume,
        "vwap": close * 1.0001,
        "turnover": volume / 1_000_000,
    }
    forward = close.pct_change().shift(-1)
    store = GlobalResearchLedger(tmp_path / "global.db")
    runner = FactorResearchRunner(
        run_dir=tmp_path / "runs",
        global_ledger=store,
    )

    assert FLAG_REGISTRY["research.global_ledger"].default is False
    manifest_fingerprints = set()
    for run_id in ("global-run-a", "global-run-b"):
        result = runner.run(
            panel,
            forward,
            methods=["gp"],
            holdout_fraction=0.0,
            save_results=False,
            cv_folds=3,
            run_id=run_id,
            seed=19,
            snapshot_metadata={"evidence_snapshot_id": "evidence-global"},
        )
        assert result["global_ledger"]["n_trials"] == 2
        manifest_fingerprints.add(result["run_manifest"]["fingerprint"])

    close = store.list_evaluations(run_id="global-run-a")
    replayed = store.replay(evidence_snapshot_id="evidence-global")
    assert len(close) == 2
    assert len(replayed) == 2
    assert all(row["run_ids"] == ["global-run-a", "global-run-b"] for row in close)
    assert len(store.list_evaluations(status="redundant")) == 1
    assert len(manifest_fingerprints) == 1
    store.close()


def test_research_runner_opt_in_persists_full_ledger_and_replay_receipt(
    ledger,
    monkeypatch,
    tmp_path,
):
    rng = np.random.default_rng(41)
    dates = pd.bdate_range("2024-01-02", periods=70)
    assets = [f"S{index}" for index in range(5)]
    close = pd.DataFrame(
        100 + rng.normal(size=(70, 5)).cumsum(axis=0),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.lognormal(15, 0.3, (70, 5)), index=dates, columns=assets,
    )
    panel = {
        "open": close * 0.999,
        "high": close * 1.001,
        "low": close * 0.998,
        "close": close,
        "volume": volume,
        "vwap": close * 1.0001,
        "turnover": volume / 1_000_000,
    }
    forward = close.pct_change().shift(-1)
    trials = TrialLedger("runner-family")
    trials.record("close", source="gp", p_value=0.01)

    def fake_mining(*_args, **_kwargs):
        return {
            "factors": [],
            "warnings": [],
            "trial_ledger": trials.to_dict(),
        }

    monkeypatch.setattr(runner_module, "run_advanced_factor_mining", fake_mining)
    runner = FactorResearchRunner(run_dir=tmp_path / "runs")

    result = runner.run(
        panel,
        forward,
        methods=["gp"],
        holdout_fraction=0.0,
        run_id="runner-opt-in",
        global_ledger=ledger,
    )

    rows = ledger.list_evaluations(run_id="runner-opt-in")
    assert len(rows) == 1
    assert rows[0]["trial_family"] == "runner-family"
    assert rows[0]["metrics"]["n_periods"] > 0
    assert result["global_ledger"]["n_trials"] == 1
    assert result["global_ledger"]["evaluation_ids"] == [
        rows[0]["evaluation_id"],
    ]
    replayed = runner.replay("runner-opt-in")
    assert replayed["replay"]["params"]["global_ledger"] == (
        result["global_ledger"]
    )

    monkeypatch.setenv(env_var_for("research.global_ledger"), "1")
    flag_db = tmp_path / "flag-global.db"
    flag_runner = FactorResearchRunner(
        run_dir=tmp_path / "flag-runs",
        global_ledger_path=flag_db,
    )
    flagged = flag_runner.run(
        panel,
        forward,
        methods=["gp"],
        holdout_fraction=0.0,
        run_id="runner-flag-opt-in",
    )

    assert flagged["global_ledger"]["database"] == str(flag_db)
    flag_store = GlobalResearchLedger(flag_db)
    try:
        flag_rows = flag_store.list_evaluations(run_id="runner-flag-opt-in")
        assert len(flag_rows) == 1
        assert flag_rows[0]["metrics"]["n_periods"] > 0
    finally:
        flag_store.close()
    assert flag_runner.replay("runner-flag-opt-in")["replay"]["params"][
        "global_ledger"
    ] == flagged["global_ledger"]
