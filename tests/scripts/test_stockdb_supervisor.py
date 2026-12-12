"""StockDB process supervision contracts for the scheduled close entry."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import stockdb_supervisor as supervisor


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "stockdb"
    (home / "pybao").mkdir(parents=True)
    (home / "pybao" / "stockdb.pyd").write_bytes(b"")
    (home / "stockdb.exe").write_bytes(b"")
    return home


def _probe(ok: bool) -> dict:
    return {
        "ok": ok,
        "stockdb_home": "D:/database/stockdb",
        "host": "127.0.0.1",
        "port": 7899,
        **({} if ok else {"error": "connection refused"}),
    }


def _no_real_pids(monkeypatch) -> None:
    """避免单测误杀本机真实 stockdb 进程。"""
    monkeypatch.setattr(supervisor, "list_stockdb_pids", lambda: [])


def test_status_is_inspectable_without_starting_a_process(
    tmp_path, monkeypatch, capsys
) -> None:
    home = _home(tmp_path)
    _no_real_pids(monkeypatch)
    monkeypatch.setattr(
        supervisor.pipeline,
        "_stockdb_preflight",
        lambda _home, _host, _port: _probe(False),
    )
    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("status must not start StockDB")
        ),
    )

    exit_code = supervisor.main([
        "status",
        "--stockdb-home",
        str(home),
    ])

    assert exit_code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "unavailable"
    assert result["ok"] is False
    assert result["error"] == "connection refused"


def test_ensure_running_is_a_noop_when_endpoint_is_healthy(
    tmp_path, monkeypatch
) -> None:
    home = _home(tmp_path)
    _no_real_pids(monkeypatch)
    monkeypatch.setattr(
        supervisor.pipeline,
        "_stockdb_preflight",
        lambda _home, _host, _port: _probe(True),
    )
    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("healthy StockDB must not be restarted")
        ),
    )

    result = supervisor.ensure_stockdb_running(str(home), "127.0.0.1", 7899)

    assert result["status"] == "running"
    assert result["started"] is False
    assert result["start_attempted"] is False
    assert result["healed_stuck"] is False


def test_ensure_running_starts_once_and_waits_until_ready(
    tmp_path, monkeypatch
) -> None:
    home = _home(tmp_path)
    _no_real_pids(monkeypatch)
    process = SimpleNamespace(pid=4321, poll=lambda: None)
    popen_calls = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return process

    monkeypatch.setattr(supervisor.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(supervisor.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        supervisor.pipeline,
        "_stockdb_preflight",
        lambda _home, _host, _port: _probe(bool(popen_calls)),
    )

    result = supervisor.ensure_stockdb_running(str(home), "127.0.0.1", 7899)

    assert result["status"] == "running"
    assert result["started"] is True
    assert result["start_attempted"] is True
    assert result["pid"] == 4321
    assert len(popen_calls) == 1
    assert popen_calls[0][0] == [str(home / "stockdb.exe")]
    assert popen_calls[0][1]["cwd"] == str(home)


def test_process_exit_and_ready_timeout_are_bounded_failures(
    tmp_path, monkeypatch
) -> None:
    home = _home(tmp_path)
    _no_real_pids(monkeypatch)
    monkeypatch.setattr(
        supervisor.pipeline,
        "_stockdb_preflight",
        lambda _home, _host, _port: _probe(False),
    )
    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        lambda *_args, **_kwargs: SimpleNamespace(pid=1, poll=lambda: 7),
    )

    exited = supervisor.ensure_stockdb_running(str(home), "127.0.0.1", 7899)

    assert exited["status"] == "unavailable"
    assert exited["started"] is True
    assert exited["process_exit_code"] == 7

    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        lambda *_args, **_kwargs: SimpleNamespace(pid=2, poll=lambda: None),
    )
    timed_out = supervisor.ensure_stockdb_running(
        str(home), "127.0.0.1", 7899, wait_seconds=0
    )

    assert timed_out["status"] == "unavailable"
    assert timed_out["supervision_error"] == "startup_timeout"


def test_diagnose_flags_stuck_process(tmp_path, monkeypatch) -> None:
    home = _home(tmp_path)
    monkeypatch.setattr(
        supervisor.pipeline,
        "_stockdb_preflight",
        lambda _home, _host, _port: _probe(False),
    )
    monkeypatch.setattr(supervisor, "list_stockdb_pids", lambda: [9001, 9002])

    diag = supervisor.diagnose_stockdb(str(home), "127.0.0.1", 7899)
    assert diag["ok"] is False
    assert diag["stuck_not_listening"] is True
    assert diag["diagnosis"] == "stuck_process"
    assert diag["pids"] == [9001, 9002]
    assert "heal" in (diag.get("hint") or "").lower() or "PID" in (diag.get("hint") or "")
    assert "daily" in diag["schedule"]


def test_ensure_heals_stuck_then_starts(tmp_path, monkeypatch) -> None:
    home = _home(tmp_path)
    kill_calls: list[list[int]] = []
    popen_calls = []
    process = SimpleNamespace(pid=5555, poll=lambda: None)

    monkeypatch.setattr(
        supervisor.pipeline,
        "_stockdb_preflight",
        lambda _home, _host, _port: _probe(bool(popen_calls)),
    )
    monkeypatch.setattr(supervisor, "list_stockdb_pids", lambda: [4242])
    monkeypatch.setattr(
        supervisor,
        "kill_stockdb_processes",
        lambda pids=None: kill_calls.append(list(pids or [])) or {
            "attempted": list(pids or []),
            "killed": list(pids or []),
            "errors": [],
            "ok": True,
        },
    )
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        lambda cmd, **kwargs: popen_calls.append((cmd, kwargs)) or process,
    )

    result = supervisor.ensure_stockdb_running(
        str(home), "127.0.0.1", 7899, heal_stuck=True,
    )
    assert kill_calls == [[4242]]
    assert result["healed_stuck"] is True
    assert result["killed_pids"] == [4242]
    assert result["ok"] is True
    assert result["started"] is True


def test_heal_is_noop_when_already_listening(tmp_path, monkeypatch) -> None:
    home = _home(tmp_path)
    monkeypatch.setattr(
        supervisor.pipeline,
        "_stockdb_preflight",
        lambda *_a, **_k: _probe(True),
    )
    monkeypatch.setattr(supervisor, "list_stockdb_pids", lambda: [1])
    monkeypatch.setattr(
        supervisor,
        "kill_stockdb_processes",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not kill")),
    )
    out = supervisor.heal_stockdb(str(home), "127.0.0.1", 7899)
    assert out["ok"] is True
    assert out["healed_stuck"] is False
    assert out["started"] is False
