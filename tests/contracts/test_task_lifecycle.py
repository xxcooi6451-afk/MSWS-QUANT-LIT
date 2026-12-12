"""Contracts for the single-process mining task lifecycle (F01)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from quant.services.factor_mining import (
    MiningTaskManager,
    TaskCancelled,
    TaskStateError,
)


def test_idempotency_key_reuses_only_the_identical_submission():
    manager = MiningTaskManager()

    first = manager.create_task({"engine": "gp_v2"}, idempotency_key="req-1")
    replay = manager.create_task({"engine": "gp_v2"}, idempotency_key="req-1")
    other = manager.create_task({"engine": "research"}, idempotency_key="req-2")

    assert replay == first
    assert other != first
    assert len(manager.list_tasks()) == 2
    with pytest.raises(ValueError, match="idempotency_key_payload_mismatch"):
        manager.create_task({"engine": "research"}, idempotency_key="req-1")


@pytest.mark.parametrize("initial_status", ["pending", "running"])
def test_cancellation_is_cooperative_and_reaches_a_terminal_state(initial_status):
    manager = MiningTaskManager()
    task_id = manager.create_task({"engine": "gp_v2"})
    if initial_status == "running":
        manager.update_task(task_id, status="running", stage="search")

    manager.request_cancel(task_id)
    assert manager.get_task(task_id).status == "cancelling"
    # A duplicate cancel request is harmless while cancellation is in flight.
    manager.request_cancel(task_id)

    with pytest.raises(TaskCancelled):
        manager.raise_if_cancelled(task_id)

    task = manager.get_task(task_id)
    assert task.status == "cancelled"
    assert task.stage == "cancelled"
    assert task.cancel_requested_at is not None


@pytest.mark.parametrize("terminal_status", ["completed", "failed", "cancelled"])
def test_terminal_tasks_cannot_be_cancelled(terminal_status):
    manager = MiningTaskManager()
    task_id = manager.create_task({})
    manager.update_task(task_id, status=terminal_status)

    with pytest.raises(TaskStateError):
        manager.request_cancel(task_id)


def test_cancellation_request_cannot_be_overwritten_by_completion():
    manager = MiningTaskManager()
    task_id = manager.create_task({"engine": "gp_v2"})
    manager.update_task(task_id, status="running", stage="search")
    manager.request_cancel(task_id)

    manager.update_task(task_id, status="completed", progress=1.0, result={"ok": True})

    task = manager.get_task(task_id)
    assert task.status == "cancelled"
    assert task.result is None


def test_failed_task_retry_creates_one_linked_attempt():
    manager = MiningTaskManager()
    original = manager.create_task({"engine": "gp_v2"})
    manager.update_task(original, status="failed", error="boom")
    started: list[str] = []
    manager.register_retry(original, started.append)

    retry = manager.retry_task(original)
    replay = manager.retry_task(original)

    assert retry != original
    assert replay == retry
    assert started == [retry]
    task = manager.get_task(retry)
    assert task.parent_task_id == original
    assert task.root_task_id == original
    assert task.attempt == 2
    assert task.status == "pending"
    assert manager.get_task(original).retried_task_id == retry


def test_retry_requires_a_failed_task_with_runtime_recovery():
    manager = MiningTaskManager()
    running = manager.create_task({})
    with pytest.raises(TaskStateError):
        manager.retry_task(running)

    manager.update_task(running, status="failed")
    with pytest.raises(TaskStateError, match="retry_unavailable_after_restart"):
        manager.retry_task(running)


def test_terminal_tasks_release_retry_closures_and_large_input_references():
    manager = MiningTaskManager()
    task_id = manager.create_task({"engine": "gp_v2"})
    manager.register_retry(task_id, lambda _task_id: None)

    manager.update_task(task_id, status="completed")

    assert task_id not in manager._retry_callbacks


@pytest.mark.parametrize("active_status", ["pending", "running", "cancelling"])
def test_restart_marks_active_tasks_interrupted(tmp_path, active_status):
    path = tmp_path / "tasks.json"
    manager = MiningTaskManager(storage_path=path)
    task_id = manager.create_task({})
    manager.update_task(task_id, status=active_status)
    completed = manager.create_task({})
    manager.update_task(completed, status="completed", result={"ok": True})

    reloaded = MiningTaskManager(storage_path=path)

    interrupted = reloaded.get_task(task_id)
    assert interrupted.status == "interrupted"
    assert interrupted.stage == "interrupted"
    assert interrupted.error == "process_restarted"
    assert reloaded.get_task(completed).status == "completed"
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted[task_id]["status"] == "interrupted"


def test_refresh_does_not_turn_live_work_into_interrupted(tmp_path):
    path = tmp_path / "tasks.json"
    manager = MiningTaskManager(storage_path=path)
    task_id = manager.create_task({})
    manager.update_task(task_id, status="running", stage="search")

    manager.refresh()

    assert manager.get_task(task_id).status == "running"


def test_legacy_work_does_not_advertise_unsupported_cancellation():
    manager = MiningTaskManager()
    task_id = manager.create_task({"max_factors": 10})

    assert not manager.can_cancel(manager.get_task(task_id))
    with pytest.raises(TaskStateError, match="task_cancellation_not_supported"):
        manager.request_cancel(task_id)


def _wait_for_terminal(manager, task_id):
    deadline = time.time() + 5
    task = manager.get_task(task_id)
    while time.time() < deadline and task.status in {
        "pending",
        "running",
        "cancelling",
    }:
        time.sleep(0.01)
        task = manager.get_task(task_id)
    return task


def test_gp_cancellation_checkpoint_stops_pipeline_and_closes_it(monkeypatch):
    from deploy import http_factor_post_routes as routes

    manager = MiningTaskManager()
    monkeypatch.setattr(routes, "get_default_task_manager", lambda: manager)
    monkeypatch.setattr(routes, "_mining_slots", None)
    started = threading.Event()
    release = threading.Event()
    closed = []

    class Pipeline:
        def __init__(self, config):
            del config
            self.progress_callback = None

        def create_task(self, panel, forward_returns, config):
            del panel, forward_returns, config
            return SimpleNamespace(task_id="inner", metadata={})

        def run_task(self, task_id):
            del task_id
            started.set()
            assert release.wait(timeout=5)
            self.progress_callback(0, 5)

        def close(self):
            closed.append(True)

    import quant.factors.mining as mining_package

    monkeypatch.setattr(mining_package, "AutoMiningPipeline", Pipeline)
    task_id = routes.FactorPostRouteMixin()._submit_gp_v2_async(
        {"engine": "gp_v2"}, panel={"close": None}
    )
    assert started.wait(timeout=5)

    manager.request_cancel(task_id)
    release.set()

    task = _wait_for_terminal(manager, task_id)
    assert task.status == "cancelled"
    assert closed == [True]


def test_gp_idempotent_replay_does_not_start_a_second_pipeline(monkeypatch):
    from deploy import http_factor_post_routes as routes

    manager = MiningTaskManager()
    monkeypatch.setattr(routes, "get_default_task_manager", lambda: manager)
    monkeypatch.setattr(routes, "_mining_slots", None)
    starts = []

    class Pipeline:
        def __init__(self, config):
            del config
            self.progress_callback = None
            self.storage = SimpleNamespace(list_factors=lambda _limit: [])

        def create_task(self, panel, forward_returns, config):
            del panel, forward_returns
            return SimpleNamespace(
                task_id="inner", metadata={}, stored_factors=[], config=config
            )

        def run_task(self, task_id):
            starts.append(task_id)

        def close(self):
            pass

    import quant.factors.mining as mining_package

    monkeypatch.setattr(mining_package, "AutoMiningPipeline", Pipeline)
    handler = routes.FactorPostRouteMixin()
    request = {"engine": "gp_v2", "idempotency_key": "same-request"}

    first = handler._submit_gp_v2_async(request, panel={"close": None})
    assert _wait_for_terminal(manager, first).status == "completed"
    replay = handler._submit_gp_v2_async(request, panel={"close": None})

    assert replay == first
    assert starts == ["inner"]


def test_gp_cancellation_is_not_swallowed_by_search_progress_observer():
    from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Search

    search = object.__new__(GPv2Search)
    search.config = SimpleNamespace(max_generations=5)

    def cancel(_generation, _max_generations):
        raise TaskCancelled("task-1")

    search.progress_callback = cancel
    with pytest.raises(TaskCancelled):
        search._notify_progress(0)


def test_research_cancellation_happens_before_candidate_replay():
    from quant.services.research_run import ResearchRunService

    manager = MiningTaskManager()

    class Runner:
        replay_calls = 0

        def run(self, *_args, **kwargs):
            manager.request_cancel(kwargs["run_id"])
            return {"run_record": {"run_id": kwargs["run_id"]}}

        def replay(self, run_id):
            self.replay_calls += 1
            return {"run_id": run_id, "candidates": []}

    runner = Runner()
    service = ResearchRunService(
        task_manager=manager,
        runner_factory=lambda: runner,
        worker=lambda callback: callback(),
    )
    task_id = service.submit(panel={}, forward_returns=None)

    assert manager.get_task(task_id).status == "cancelled"
    assert runner.replay_calls == 0


def test_research_failed_run_retries_with_same_runtime_inputs():
    from quant.services.research_run import ResearchRunService

    manager = MiningTaskManager()

    class Runner:
        def __init__(self):
            self.calls = 0
            self.run_id = None

        def run(self, *_args, **kwargs):
            self.calls += 1
            self.run_id = kwargs["run_id"]
            if self.calls == 1:
                raise RuntimeError("temporary failure")
            return {"run_record": {"run_id": self.run_id}}

        def replay(self, run_id):
            assert run_id == self.run_id
            return {"run_id": run_id, "candidates": []}

    runner = Runner()
    service = ResearchRunService(
        task_manager=manager,
        runner_factory=lambda: runner,
        worker=lambda callback: callback(),
    )
    original = service.submit(panel={}, forward_returns=None)
    assert manager.get_task(original).status == "failed"

    retry = manager.retry_task(original)

    assert runner.calls == 2
    assert manager.get_task(retry).status == "completed"
    assert manager.get_task(retry).parent_task_id == original
    assert manager.get_task(retry).attempt == 2


def test_task_cancel_and_retry_http_commands(monkeypatch):
    from deploy import http_factor_post_routes as routes

    class Handler(routes.FactorPostRouteMixin):
        def _json(self, payload, status=200):
            return {**payload, "http_status": status}

        def _err(self, status, message):
            return {
                "ok": False,
                "error": message,
                "http_status": status,
            }

    manager = MiningTaskManager()
    monkeypatch.setattr(routes, "get_default_task_manager", lambda: manager)
    handler = Handler()
    running = manager.create_task({"engine": "gp_v2"})
    manager.update_task(running, status="running")

    cancelled = handler.cancel_mining_task({"task_id": running})
    assert cancelled["http_status"] == 200
    assert cancelled["status"] == "cancelling"
    with pytest.raises(TaskCancelled):
        manager.raise_if_cancelled(running)
    terminal = handler.cancel_mining_task({"task_id": running})
    assert terminal["http_status"] == 409

    failed = manager.create_task({})
    manager.update_task(failed, status="failed")
    started = []
    manager.register_retry(failed, started.append)
    retried = handler.retry_mining_task({"task_id": failed})

    assert retried["http_status"] == 200
    assert retried["parent_task_id"] == failed
    assert retried["attempt"] == 2
    assert started == [retried["task_id"]]
    assert handler.cancel_mining_task({"task_id": "../bad"})["http_status"] == 400
    assert handler.retry_mining_task({"task_id": "missing"})["http_status"] == 404


def test_windows_start_enables_persistent_task_recovery():
    root = Path(__file__).resolve().parents[2]
    starter = (root / "deploy" / "prod_start.ps1").read_text(encoding="utf-8")
    ignored = (root / ".gitignore").read_text(encoding="utf-8")

    assert "QUANT_MINING_TASKS" in starter
    assert "deploy\\data\\mining_tasks.json" in starter
    assert "deploy/data/mining_tasks.json" in ignored
