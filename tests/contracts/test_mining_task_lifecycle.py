"""Contracts for reliable local mining-task lifecycle management."""
from __future__ import annotations

import pytest

from quant.services.factor_mining import MiningTaskManager, TaskCancelled


def test_same_idempotency_key_reuses_the_original_task():
    manager = MiningTaskManager()

    first = manager.create_task(
        {"engine": "gp_v2", "symbols": ["AAA"]},
        idempotency_key="request-123",
    )
    second = manager.create_task(
        {"engine": "gp_v2", "symbols": ["AAA"]},
        idempotency_key="request-123",
    )

    assert second == first
    assert len(manager.list_tasks()) == 1


def test_cooperative_cancellation_is_observable_at_execution_checkpoints():
    manager = MiningTaskManager()
    task_id = manager.create_task({"engine": "gp_v2"})
    manager.update_task(task_id, status="running", stage="search")

    assert manager.cancel_task(task_id) is True
    assert manager.get_task(task_id).status == "cancelling"
    with pytest.raises(TaskCancelled):
        manager.raise_if_cancelled(task_id)


def test_retry_creates_one_linked_attempt_and_rejects_completed_tasks():
    manager = MiningTaskManager()
    failed_id = manager.create_task(
        {"engine": "gp_v2", "nested": {"seed": 23}},
        idempotency_key="original-request",
    )
    manager.update_task(failed_id, status="failed", error="provider unavailable")
    completed_id = manager.create_task({"engine": "gp_v2"})
    manager.update_task(completed_id, status="completed", result={"ok": True})
    manager.register_retry(failed_id, lambda _retry_id: None)

    retry_id = manager.retry_task(failed_id)
    repeated_retry_id = manager.retry_task(failed_id)

    assert retry_id != failed_id
    assert repeated_retry_id == retry_id
    retry = manager.get_task(retry_id)
    assert retry.parent_task_id == failed_id
    assert retry.attempt == 2
    assert retry.input_params == {"engine": "gp_v2", "nested": {"seed": 23}}
    assert retry.status == "pending"
    with pytest.raises(ValueError, match="only_failed_tasks_can_be_retried"):
        manager.retry_task(completed_id)
