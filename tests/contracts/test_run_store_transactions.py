"""RunStore transaction boundary contracts."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from quant.store.run_store import RunStore


def _record() -> dict:
    return {
        "strategy_id": "ma_cross",
        "strategy_version": "v1",
        "status": "COMPLETED",
        "integrity_status": "PENDING",
        "integrity_score": 0.0,
    }


def test_transaction_commits_successful_updates(tmp_path: Path) -> None:
    store = RunStore(str(tmp_path / "transactions.db"))
    run_id = store.insert_run(_record())

    with store.transaction() as conn:
        conn.execute(
            "UPDATE backtest_run SET strategy_id = ? WHERE run_id = ?",
            ("strategy-in-transaction", run_id),
        )

    assert store.get_run(run_id)["strategy_id"] == "strategy-in-transaction"


def test_transaction_rolls_back_failed_updates(tmp_path: Path) -> None:
    store = RunStore(str(tmp_path / "rollback.db"))
    run_id = store.insert_run(_record())

    with pytest.raises(RuntimeError, match="simulated failure"):
        with store.transaction() as conn:
            conn.execute(
                "UPDATE backtest_run SET strategy_id = ? WHERE run_id = ?",
                ("must-not-persist", run_id),
            )
            raise RuntimeError("simulated failure")

    assert store.get_run(run_id)["strategy_id"] == "ma_cross"


def test_transaction_closes_its_connection(tmp_path: Path) -> None:
    store = RunStore(str(tmp_path / "closed.db"))
    run_id = store.insert_run(_record())
    connections: list[sqlite3.Connection] = []

    with store.transaction() as conn:
        connections.append(conn)
        conn.execute(
            "UPDATE backtest_run SET strategy_id = ? WHERE run_id = ?",
            ("updated", run_id),
        )

    with pytest.raises(sqlite3.ProgrammingError):
        connections[0].execute("SELECT 1")
