"""Trading-day entry tests for the after-close theme pipeline."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from scripts import theme_close_acceptance as acceptance


@pytest.fixture(autouse=True)
def _stub_operational_acceptance(monkeypatch, tmp_path) -> None:
    from scripts import theme_close_daily as daily

    monkeypatch.setattr(daily, "LOCK_PATH", tmp_path / "theme_close.lock")
    monkeypatch.setattr(daily, "_today", lambda: date(2026, 11, 26))
    monkeypatch.setattr(acceptance, "main", lambda _argv: 0)
    monkeypatch.setattr(
        daily.stockdb_supervisor,
        "ensure_stockdb_running",
        lambda _home, _host, _port: {
            "ok": True,
            "status": "running",
            "started": False,
            "start_attempted": False,
        },
    )


def test_daily_entry_skips_closed_calendar_and_delegates_open_day(
    monkeypatch, capsys
) -> None:
    from scripts import theme_close_daily as daily

    calls = []
    monkeypatch.setattr(
        daily.pipeline,
        "main",
        lambda argv: calls.append(argv) or 0,
    )
    monkeypatch.setattr(daily, "_today", lambda: date(2026, 11, 22))

    assert daily.main([]) == 0
    skipped = json.loads(capsys.readouterr().out)
    assert skipped["status"] == "skipped"
    assert skipped["reason"] == "non_trading_day"
    assert skipped["trade_date"] == "2026-11-22"
    assert calls == []

    monkeypatch.setattr(daily, "_today", lambda: date(2026, 11, 23))
    assert daily.main(["--stockdb-home", "D:/database/stockdb"]) == 0
    assert calls == [[
        "--date", "20261123",
        "--stockdb-home", "D:/database/stockdb",
    ]]


def test_explicit_date_dry_run_does_not_execute_pipeline(
    monkeypatch, capsys
) -> None:
    from scripts import theme_close_daily as daily

    calls = []
    monkeypatch.setattr(
        daily.pipeline,
        "main",
        lambda argv: calls.append(argv) or 0,
    )

    exit_code = daily.main([
        "--date", "2026-11-22",
        "--stockdb-home", "D:/database/stockdb",
        "--dry-run",
    ])

    assert exit_code == 0
    assert calls == []
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "dry_run"
    assert result["trade_date"] == "2026-11-22"
    assert result["stockdb_home"] == "D:/database/stockdb"
    assert result["pipeline_argv"] == [
        "--date", "20261122",
        "--stockdb-home", "D:/database/stockdb",
    ]


def test_lock_contention_blocks_duplicate_and_release_allows_retry(
    tmp_path, monkeypatch, capsys
) -> None:
    from scripts import theme_close_daily as daily

    lock_path = tmp_path / "theme_close.lock"
    monkeypatch.setattr(daily, "LOCK_PATH", lock_path)
    calls = []
    monkeypatch.setattr(
        daily.pipeline,
        "main",
        lambda argv: calls.append(argv) or 0,
    )
    holder = daily._acquire_lock(lock_path)
    assert holder is not None

    try:
        assert daily.main(["--date", "20261123"]) == 1
        blocked = json.loads(capsys.readouterr().out)
        assert blocked["ok"] is False
        assert blocked["reason"] == "already_running"
        assert calls == []
    finally:
        daily._release_lock(holder)

    assert daily.main(["--date", "20261123"]) == 0
    assert calls == [["--date", "20261123"]]


def test_pipeline_success_requires_acceptance_and_propagates_its_exit_code(
    monkeypatch, capsys
) -> None:
    from scripts import theme_close_daily as daily

    monkeypatch.setattr(daily.pipeline, "main", lambda _argv: 0)
    acceptance_calls = []
    monkeypatch.setattr(
        acceptance,
        "main",
        lambda argv: acceptance_calls.append(argv) or 0,
    )

    assert daily.main(["--date", "20261124"]) == 0
    assert acceptance_calls == [[
        "--date", "20261124",
        "--execution-mode", "recovered_offline",
    ]]

    monkeypatch.setattr(acceptance, "main", lambda _argv: 2)
    assert daily.main(["--date", "20261124"]) == 2

    acceptance_calls.clear()
    monkeypatch.setattr(daily.pipeline, "main", lambda _argv: 2)
    assert daily.main(["--date", "20261124"]) == 2
    assert acceptance_calls == []
    capsys.readouterr()


def test_scheduled_entry_ensures_stockdb_before_pipeline(
    monkeypatch, capsys
) -> None:
    from scripts import theme_close_daily as daily

    calls = []
    monkeypatch.setattr(
        daily.stockdb_supervisor,
        "ensure_stockdb_running",
        lambda home, host, port: calls.append((home, host, port)) or {
            "ok": True,
            "status": "running",
            "started": True,
            "start_attempted": True,
        },
    )
    monkeypatch.setattr(
        daily.pipeline,
        "main",
        lambda argv: calls.append(argv) or 0,
    )
    monkeypatch.setenv("STOCKDB_HOST", "127.0.0.1")
    monkeypatch.setenv("STOCKDB_PORT", "7899")

    assert daily.main(["--date", "20261124", "--stockdb-home", "D:/db"]) == 0

    assert calls == [
        ("D:/db", "127.0.0.1", "7899"),
        ["--date", "20261124", "--stockdb-home", "D:/db"],
    ]
    ready = json.loads(capsys.readouterr().out)
    assert ready["status"] == "stockdb_ready"
    assert ready["stockdb"]["started"] is True


def test_historical_recovery_is_labelled_and_passed_to_acceptance(
    monkeypatch, capsys
) -> None:
    from scripts import theme_close_daily as daily

    monkeypatch.setattr(daily, "_today", lambda: date(2026, 11, 26))
    monkeypatch.setattr(daily.pipeline, "main", lambda _argv: 0)
    acceptance_calls = []
    monkeypatch.setattr(
        acceptance,
        "main",
        lambda argv: acceptance_calls.append(argv) or 0,
    )

    assert daily.main(["--date", "20261124"]) == 0

    assert acceptance_calls == [[
        "--date", "20261124",
        "--execution-mode", "recovered_offline",
    ]]
    ready = json.loads(capsys.readouterr().out)
    assert ready["execution_mode"] == "recovered_offline"


def test_failed_stockdb_supervision_blocks_pipeline_and_acceptance(
    monkeypatch, capsys
) -> None:
    from scripts import theme_close_daily as daily

    monkeypatch.setattr(
        daily.stockdb_supervisor,
        "ensure_stockdb_running",
        lambda _home, _host, _port: {
            "ok": False,
            "status": "unavailable",
            "error": "connection refused",
        },
    )
    monkeypatch.setattr(
        daily.pipeline,
        "main",
        lambda _argv: (_ for _ in ()).throw(
            AssertionError("pipeline must remain fail-closed")
        ),
    )

    assert daily.main(["--date", "20261124"]) == 1

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed"
    assert result["step"] == "stockdb_supervision"
    assert result["stockdb"]["status"] == "unavailable"


def test_non_execution_paths_never_invoke_stockdb_supervision(
    tmp_path, monkeypatch, capsys
) -> None:
    from scripts import theme_close_daily as daily

    monkeypatch.setattr(
        daily.stockdb_supervisor,
        "ensure_stockdb_running",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("this path must not start StockDB")
        ),
    )
    monkeypatch.setattr(daily.pipeline, "main", lambda _argv: 0)
    monkeypatch.setattr(daily, "_today", lambda: date(2026, 11, 22))
    assert daily.main([]) == 0
    capsys.readouterr()

    assert daily.main(["--date", "20261124", "--dry-run"]) == 0
    capsys.readouterr()

    monkeypatch.setattr(daily, "LOCK_PATH", tmp_path / "theme_close.lock")
    holder = daily._acquire_lock(daily.LOCK_PATH)
    assert holder is not None
    try:
        assert daily.main(["--date", "20261124"]) == 1
    finally:
        daily._release_lock(holder)
    assert json.loads(capsys.readouterr().out)["reason"] == "already_running"


def test_windows_scheduler_scripts_preserve_exit_codes_and_require_opt_in() -> None:
    root = Path(__file__).resolve().parents[2]
    launcher = (root / "scripts" / "run_theme_close.ps1").read_text(
        encoding="utf-8"
    )
    (root / "scripts" / "run_theme_close.ps1").read_bytes().decode("ascii")
    installer = (root / "scripts" / "install_theme_close_task.ps1").read_text(
        encoding="utf-8"
    )

    assert "theme_close_daily.py" in launcher
    assert "STOCKDB_HOME" in launcher
    assert "$LASTEXITCODE" in launcher
    assert "StartTime = '19:30'" in installer
    assert "[switch]$Register" in installer
    assert "if (-not $Register)" in installer
    assert "run_theme_close.ps1" in installer
    assert "-AllowStartIfOnBatteries" in installer
    assert "-DontStopIfGoingOnBatteries" in installer


def test_stockdb_preflight_scheduler_has_two_logged_checks() -> None:
    root = Path(__file__).resolve().parents[2]
    launcher_path = root / "scripts" / "run_stockdb_supervisor.ps1"
    launcher = launcher_path.read_text(encoding="utf-8")
    launcher_path.read_bytes().decode("ascii")
    installer = (root / "scripts" / "install_theme_close_task.ps1").read_text(
        encoding="utf-8"
    )

    assert "stockdb_supervisor.py" in launcher
    assert "ensure-running" in launcher
    assert "stockdb_supervisor.log" in launcher
    assert "$LASTEXITCODE" in launcher
    assert "VibeTradingStockDBPreflight" in installer
    assert "'18:45'" in installer
    assert "'19:25'" in installer
    assert "run_stockdb_supervisor.ps1" in installer
    assert "ensure-running" in installer
