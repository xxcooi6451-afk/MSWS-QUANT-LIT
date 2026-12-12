"""HTTP-facing request behavior for immutable-snapshot mining."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd
import pytest

import deploy.http_factor_post_routes as factor_post_routes
import deploy.http_factor_routes as factor_routes
from deploy.http_factor_post_routes import FactorPostRouteMixin
from deploy.http_factor_routes import FactorRouteMixin
from quant.factors.lifecycle import LifecycleApproval, LifecycleTransitionError
from quant.factors.mining.factor_library import FactorStorage
from quant.services.factor_mining import MiningTaskManager
from quant.services.research_run import ResearchRunService


class _Handler(FactorPostRouteMixin):
    def __init__(self):
        self.submitted = None
        self.research_submitted = None

    def _json(self, payload, _code=200):
        return payload

    def _err(self, code, message):
        return {"ok": False, "http_status": code, "error": message}

    def _submit_gp_v2_async(self, mining_request, panel=None, forward_returns=None):
        self.submitted = (mining_request, panel, forward_returns)
        return "task-1"

    def _submit_research_async(
        self, mining_request, panel=None, forward_returns=None
    ):
        self.research_submitted = (mining_request, panel, forward_returns)
        return "research-task-1"


def _request(**overrides):
    payload = {
        "engine": "gp_v2",
        "symbols": [f"S{index:02d}" for index in range(12)],
        "snapshot_id": "SNAP-API-001",
        "as_of": "2024-01-31",
        "universe_id": "UNIVERSE-V1",
        "random_state": 23,
    }
    payload.update(overrides)
    return payload


def test_sync_snapshot_validation_error_is_explicit_and_does_not_fetch():
    handler = _Handler()
    response = handler.mine_factors(_request(snapshot_id="../outside"))

    assert response["ok"] is False
    assert response["http_status"] == 400
    assert "snapshot_id" in response["error"]
    assert handler.submitted is None


def test_async_snapshot_submission_preserves_identity_and_seed():
    handler = _Handler()
    response = handler.mine_factors(_request(**{"async": True}))

    assert response["ok"] is True
    assert response["task_id"] == "task-1"
    request, panel, forward_returns = handler.submitted
    assert panel is None and forward_returns is None
    assert request["snapshot_id"] == "SNAP-API-001"
    assert request["as_of"] == "2024-01-31"
    assert request["universe_id"] == "UNIVERSE-V1"
    assert request["random_state"] == 23
    assert request["use_panel_ic"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    [("population_size", 101), ("max_generations", 31), ("n_jobs", 5)],
)
def test_nightly_budget_rejects_excessive_compute(field, value):
    handler = _Handler()
    response = handler.mine_factors(
        _request(**{"async": True, "nightly": True, field: value})
    )

    assert response["ok"] is False
    assert response["http_status"] == 400
    assert field in response["error"]
    assert handler.submitted is None


def test_nightly_task_is_async_and_exposes_normalized_budget():
    handler = _Handler()
    response = handler.mine_factors(
        _request(**{"async": True, "nightly": True})
    )

    assert response["ok"] is True
    request, _panel, _forward = handler.submitted
    assert request["nightly"] is True
    assert request["budget"] == {
        "population_size": 100,
        "max_generations": 30,
        "n_jobs": 2,
        "max_factors": 10,
    }


def test_nightly_mode_cannot_run_synchronously():
    handler = _Handler()
    response = handler.mine_factors(_request(nightly=True))

    assert response["http_status"] == 400
    assert "async" in response["error"]
    assert handler.submitted is None


def test_task_stage_history_preserves_failure_context():
    manager = MiningTaskManager()
    task_id = manager.create_task({"nightly": True})
    manager.update_task(task_id, status="running", stage="data_fetch")
    manager.update_task(task_id, status="running", stage="search", progress=0.4)
    manager.update_task(task_id, status="failed", error="provider unavailable")

    task = manager.get_task(task_id)
    assert task.stage == "failed"
    assert task.error == "provider unavailable"
    assert [event["stage"] for event in task.stage_history] == [
        "queued",
        "data_fetch",
        "search",
        "failed",
    ]
    assert task.stage_history[-1]["error"] == "provider unavailable"


def _research_record(
    run_id="run-1", promotion_status="simulation_eligible"
):
    return {
        "run_id": run_id,
        "status": "complete",
        "data_provenance": {
            "snapshot_id": "SNAP-1",
            "as_of": "2026-01-31",
        },
        "replay": {
            "seed": 23,
            "inputs": {"data_fingerprint": "panel-fingerprint"},
            "params": {"snapshot_metadata": {"snapshot_id": "SNAP-1"}},
        },
        "proposal_hypotheses": [{
            "expression": "ts_mean(close, 10)",
            "canonical": "ts_mean(close, 10)",
            "parent_ids": ["parent-1"],
            "ast_hash": "ast-1",
            "hypothesis": "mean reversion",
        }],
        "trial_ledger": {
            "trial_family": "advanced_mining",
            "n_trials": 2,
            "n_evaluations": 4,
            "coverage_status": "complete",
            "trials": [{
                "trial_id": "trial-1",
                "expression": "ts_mean(close, 10)",
                "evaluation_count": 3,
                "status": "ok",
            }],
        },
        "global_ledger": {
            "family_id": "family-1",
            "evaluation_ids": ["evaluation-1"],
        },
        "sequential_validation": {
            "family_id": "family-1",
            "algorithm": "linear_bonferroni_v1",
            "decision_ids": ["decision-1"],
        },
        "simulation_candidates": (
            ["candidate-1"] if promotion_status == "simulation_eligible" else []
        ),
        "candidates": [{
            "candidate_id": "candidate-1",
            "research_run_id": run_id,
            "method": "gp",
            "expression": "ts_mean(close, 10)",
            "parameters": {},
            "trial_id": "trial-1",
            "validation": {
                "oos": {
                    "ic_mean": 0.02,
                    "icir": 0.4,
                    "stability": 0.8,
                    "p_value": 0.01,
                    "composite_score": 0.5,
                    "n_samples": 40,
                },
            },
            "promotion_status": promotion_status,
            "promotion_blocks": [],
            "sequential_validation": {
                "decision_id": "decision-1",
                "family_id": "family-1",
                "evaluation_id": "evaluation-1",
                "run_id": run_id,
                "algorithm": "linear_bonferroni_v1",
                "status": "accepted",
                "passed": True,
            },
        }],
    }


class _FakeRunner:
    def __init__(self, record):
        self.record = record
        self.calls = []

    def run(self, *_args, **kwargs):
        self.calls.append(kwargs)
        run_id = kwargs["run_id"]
        self.record["run_id"] = run_id
        self.record["candidates"][0]["research_run_id"] = run_id
        if self.record["candidates"][0].get("sequential_validation"):
            self.record["candidates"][0]["sequential_validation"]["run_id"] = (
                run_id
            )
        return {"run_record": {"run_id": run_id}}

    def replay(self, run_id):
        assert run_id == self.record["run_id"]
        return deepcopy(self.record)


def _service(record, storage=None):
    runner = _FakeRunner(record)
    tasks = MiningTaskManager()
    service = ResearchRunService(
        task_manager=tasks,
        runner_factory=lambda: runner,
        storage=storage,
        worker=lambda callback: callback(),
    )
    return service, tasks, runner


def test_candidate_query_joins_lineage_snapshot_oos_trials_and_cost():
    service, _tasks, _runner = _service(_research_record())

    detail = service.candidate("run-1", "candidate-1")

    assert detail["candidate"]["validation"]["oos"]["icir"] == 0.4
    assert detail["lineage"] == {
        "parent_ids": ["parent-1"],
        "ast_hash": "ast-1",
        "hypothesis": "mean reversion",
    }
    assert detail["data_snapshot"]["snapshot_id"] == "SNAP-1"
    assert detail["trial_family"]["n_trials"] == 2
    assert detail["trial_family"]["trial"]["evaluation_count"] == 3
    assert detail["cost"]["evaluations"] == 3
    assert detail["lifecycle"]["lifecycle_state"] == "research"
    assert detail["relations"] == []


def test_inline_research_task_records_stages_and_registers_candidate():
    storage = FactorStorage(":memory:")
    try:
        service, tasks, runner = _service(_research_record(), storage)
        task_id = service.submit(
            panel={},
            forward_returns=pd.DataFrame(),
            methods=["gp"],
            snapshot_metadata={"snapshot_id": "SNAP-1"},
            seed=23,
        )

        task = tasks.get_task(task_id)
        assert task.status == "completed"
        assert [event["stage"] for event in task.stage_history] == [
            "queued",
            "validation",
            "search",
            "candidate_persist",
            "completed",
        ]
        assert runner.calls[0]["run_id"] == task_id
        assert runner.calls[0]["save_results"] is False
        stored = storage.get("candidate-1")
        assert stored.lifecycle_state.value == "research"
        assert len(storage.list_metric_history("candidate-1")) == 1
        assert service.candidate(task_id, "candidate-1")["lifecycle"][
            "lifecycle_version"
        ] == 0
    finally:
        storage.close()


def test_promotion_is_simulation_by_default_and_active_needs_permission():
    storage = FactorStorage(":memory:")
    try:
        service, _tasks, _runner = _service(_research_record(), storage)
        task_id = service.submit(panel={}, forward_returns=pd.DataFrame())
        approval = LifecycleApproval(
            approval_id="approval-1",
            approved_by="reviewer",
            scope="simulation",
            approved_at=datetime(2026, 1, 1),
        )

        with pytest.raises(PermissionError, match="active permission"):
            service.promote(
                task_id,
                "candidate-1",
                target="active",
                approval=approval,
                actor="reviewer",
            )
        promoted = service.promote(
            task_id,
            "candidate-1",
            approval=approval,
            actor="reviewer",
            now=datetime(2026, 1, 1),
        )

        assert promoted["lifecycle"]["lifecycle_state"] == "simulation"
        assert promoted["candidate"]["promotion_status"] == "simulation_eligible"
    finally:
        storage.close()


def test_research_only_candidate_cannot_be_promoted():
    storage = FactorStorage(":memory:")
    try:
        service, _tasks, _runner = _service(
            _research_record(promotion_status="research_only"), storage
        )
        task_id = service.submit(panel={}, forward_returns=pd.DataFrame())
        approval = LifecycleApproval(
            approval_id="approval-1",
            approved_by="reviewer",
            scope="simulation",
            approved_at=datetime(2026, 1, 1),
        )

        with pytest.raises(LifecycleTransitionError) as error:
            service.promote(
                task_id,
                "candidate-1",
                approval=approval,
                actor="reviewer",
            )

        assert error.value.code == "promotion_gate"
    finally:
        storage.close()


@pytest.mark.parametrize("bypass", ["legacy", "candidate_only", "wrong_family"])
def test_legacy_or_unlinked_sequential_receipts_cannot_be_promoted(bypass):
    storage = FactorStorage(":memory:")
    try:
        record = _research_record()
        if bypass == "legacy":
            record.pop("global_ledger")
            record.pop("sequential_validation")
            record["candidates"][0].pop("sequential_validation")
        elif bypass == "candidate_only":
            record.pop("global_ledger")
            record.pop("sequential_validation")
        else:
            record["candidates"][0]["sequential_validation"]["family_id"] = (
                "other-family"
            )
        service, _tasks, _runner = _service(record, storage)
        task_id = service.submit(panel={}, forward_returns=pd.DataFrame())
        approval = LifecycleApproval(
            approval_id="approval-legacy",
            approved_by="reviewer",
            scope="simulation",
            approved_at=datetime(2026, 1, 1),
        )

        detail = service.candidate(task_id, "candidate-1")
        assert detail["candidate"]["promotion_status"] == "research_only"
        run_view = service.research_run(task_id)
        assert run_view["simulation_candidates"] == []
        assert run_view["candidates"][0]["promotion_status"] == "research_only"
        assert run_view["factors"][0]["promotion_status"] == "research_only"
        assert "sequential_receipt_unverified" in detail["candidate"][
            "promotion_blocks"
        ]
        with pytest.raises(LifecycleTransitionError) as error:
            service.promote(
                task_id,
                "candidate-1",
                approval=approval,
                actor="reviewer",
            )
        assert error.value.code == "promotion_gate"
    finally:
        storage.close()


def test_research_engine_submits_nightly_task_through_shared_service():
    handler = _Handler()
    response = handler.mine_factors(
        _request(**{
            "async": True,
            "nightly": True,
            "engine": "research",
        })
    )

    assert response["ok"] is True
    assert response["task_id"] == "research-task-1"
    request, panel, forward = handler.research_submitted
    assert request["engine"] == "research"
    assert request["budget"]["population_size"] == 100
    assert panel is None and forward is None


def test_research_engine_requires_an_immutable_snapshot():
    handler = _Handler()
    response = handler.mine_factors(_request(**{
        "async": True,
        "nightly": True,
        "engine": "research",
        "snapshot_id": None,
        "as_of": None,
        "universe_id": None,
        "symbols": ["S01", "S02", "S03"],
    }))

    assert response["http_status"] == 400
    assert "快照" in response["error"]
    assert handler.research_submitted is None


class _QueryHandler(FactorRouteMixin):
    def _json(self, payload, _code=200):
        return payload

    def _err(self, code, message):
        return {"ok": False, "http_status": code, "error": message}


def test_candidate_http_query_uses_read_only_research_service(monkeypatch):
    service, _tasks, _runner = _service(_research_record())
    monkeypatch.setattr(
        factor_routes, "get_default_research_run_service", lambda: service
    )

    response = _QueryHandler()._handle_factor_research_candidate(
        urlparse(
            "/api/factors/research/candidate"
            "?run_id=run-1&candidate_id=candidate-1"
        )
    )

    assert response["ok"] is True
    assert response["data_snapshot"]["snapshot_id"] == "SNAP-1"
    assert response["trial_family"]["n_evaluations"] == 4


def test_task_status_exposes_stage_history_and_budget(monkeypatch):
    manager = MiningTaskManager()
    task_id = manager.create_task({
        "nightly": True,
        "budget": {"population_size": 100},
    })
    manager.update_task(task_id, status="running", stage="search", progress=0.25)
    monkeypatch.setattr(
        factor_routes, "get_default_task_manager", lambda: manager
    )

    response = _QueryHandler()._handle_factor_mine_status(
        urlparse(f"/api/factors/mine/status?id={task_id}")
    )

    assert response["stage"] == "search"
    assert response["budget"] == {"population_size": 100}
    assert response["stage_history"][-1]["stage"] == "search"


def test_active_http_promotion_cannot_self_grant_role(monkeypatch):
    service, _tasks, _runner = _service(_research_record())
    monkeypatch.setattr(
        factor_post_routes, "get_default_research_run_service", lambda: service
    )
    monkeypatch.delenv("VIBE_FACTOR_ACTIVE_TOKEN", raising=False)
    handler = _Handler()

    response = handler.promote_research_candidate({
        "run_id": "run-1",
        "candidate_id": "candidate-1",
        "target": "active",
        "role": "admin",
    })

    assert response["http_status"] == 403
    assert response["error"] == "active_permission_required"


def test_http_promotion_defaults_to_simulation_with_server_reviewer(monkeypatch):
    storage = FactorStorage(":memory:")
    try:
        service, _tasks, _runner = _service(_research_record(), storage)
        task_id = service.submit(panel={}, forward_returns=pd.DataFrame())
        monkeypatch.setattr(
            factor_post_routes, "get_default_research_run_service", lambda: service
        )
        monkeypatch.setenv("VIBE_FACTOR_REVIEWER", "server-reviewer")

        response = _Handler().promote_research_candidate({
            "run_id": task_id,
            "candidate_id": "candidate-1",
            "role": "admin",
            "approved_by": "client-impersonation",
        })

        assert response["lifecycle"]["lifecycle_state"] == "simulation"
        event = storage.list_lifecycle_history("candidate-1")[-1]
        assert event["actor"] == "server-reviewer"
        assert event["approved_by"] == "server-reviewer"
        assert event["approval_scope"] == "simulation"
    finally:
        storage.close()
