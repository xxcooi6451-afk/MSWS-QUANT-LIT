"""收盘题材流水线的命令编排与质量门禁契约。"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

from scripts import theme_close_pipeline as pipeline


def _stub_radar(monkeypatch: pytest.MonkeyPatch) -> None:
    radar = SimpleNamespace(
        get_theme_persistence=lambda **_kwargs: {
            "trade_date": "2026-11-17",
            "mainline": {"primary": {"label": "测试主线"}},
        }
    )
    monkeypatch.setitem(sys.modules, "deploy.theme_radar", radar)
    monkeypatch.setattr(
        pipeline,
        "_stockdb_preflight",
        lambda home, host, port: {
            "ok": True,
            "stockdb_home": home,
            "host": host,
            "port": port,
        },
    )


def test_historical_date_flows_through_tdx_stockdb_and_fflow(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _stub_radar(monkeypatch)
    commands: list[list[str]] = []

    def fake_run(cmd: list[str]) -> dict:
        commands.append(cmd)
        stdout = ""
        if any("tdx_build_concept_db.py" in part for part in cmd):
            stdout = "snapshot=tdx-test-snapshot created=False"
        if any("stockdb_theme_fund.py" in part for part in cmd):
            stdout = json.dumps(
                {
                    "ok": True,
                    "outputs": {
                        "hotspot_evidence": "D:/reports/evidence.json",
                        "reconcile": "D:/reports/reconcile.json",
                    },
                }
            )
        if any("stockdb_theme_fund_shadow.py" in part for part in cmd):
            stdout = json.dumps({
                "paired_days": 3,
                "gate": {"pass": False, "reason": "requires_more_samples"},
                "production_integration_allowed": False,
                "report": "D:/reports/shadow.md",
            })
        return {"cmd": cmd, "returncode": 0, "stdout": stdout, "stderr": ""}

    monkeypatch.setattr(pipeline, "_run", fake_run)

    assert pipeline.main(["--date", "2026-11-17"]) == 0

    by_script = {
        next(
            (Path(part).name for part in cmd if part.endswith(".py")),
            "",
        ): cmd
        for cmd in commands
    }
    assert by_script["em_zt_ladder.py"][-1] == "20261117"
    tdx_cmd = by_script["tdx_build_concept_db.py"]
    assert "--rebuild" in tdx_cmd
    assert "--skip-top-concepts" in tdx_cmd
    assert tdx_cmd[tdx_cmd.index("--ingest-zt") + 1].endswith(
        "lianban_ladder_20261117.csv"
    )
    assert commands.index(by_script["tdx_build_concept_db.py"]) < commands.index(
        by_script["stockdb_theme_fund.py"]
    )
    assert commands.index(by_script["em_concept_fflow_hist.py"]) < commands.index(
        by_script["stockdb_theme_fund.py"]
    )

    fflow_cmd = by_script["em_concept_fflow_hist.py"]
    assert fflow_cmd[fflow_cmd.index("--to") + 1] == "20261117"
    assert fflow_cmd[fflow_cmd.index("--from") + 1] == "20261021"
    stockdb_cmd = by_script["stockdb_theme_fund.py"]
    assert stockdb_cmd[stockdb_cmd.index("--date") + 1] == "20261117"
    shadow_cmd = by_script["stockdb_theme_fund_shadow.py"]
    assert shadow_cmd[shadow_cmd.index("--end") + 1] == "20261117"
    assert shadow_cmd[shadow_cmd.index("--membership-mode") + 1] == (
        "point_in_time"
    )
    assert shadow_cmd[shadow_cmd.index("--out-dir") + 1].endswith(
        "shadow_pit/through_20261117"
    )
    assert commands.index(by_script["stockdb_theme_fund.py"]) < commands.index(
        shadow_cmd
    )

    summary = json.loads(capsys.readouterr().out)
    assert summary["trade_date"] == "2026-11-17"
    assert summary["artifacts"]["tdx_snapshot_id"] == "tdx-test-snapshot"
    assert summary["artifacts"]["stockdb"]["hotspot_evidence"] == (
        "D:/reports/evidence.json"
    )
    assert summary["artifacts"]["shadow"]["paired_days"] == 3
    assert summary["artifacts"]["shadow"]["report"] == "D:/reports/shadow.md"
    assert summary["ranking_integration"] == "disabled"


def test_new_collection_steps_have_explicit_skip_switches(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _stub_radar(monkeypatch)
    commands: list[list[str]] = []

    def fake_run(cmd: list[str]) -> dict:
        commands.append(cmd)
        return {"cmd": cmd, "returncode": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(pipeline, "_run", fake_run)

    assert (
        pipeline.main(
            [
                "--date",
                "20261117",
                "--skip-sectors",
                "--skip-zt-ladder",
                "--skip-fflow-hist",
                "--skip-tdx-concepts",
                "--skip-stockdb",
                "--skip-theme-daily",
                "--skip-shadow",
            ]
        )
        == 0
    )

    scripts = [part for cmd in commands for part in cmd if part.endswith(".py")]
    assert [Path(part).name for part in scripts] == ["theme_persistence_page.py"]
    summary = json.loads(capsys.readouterr().out)
    assert summary["artifacts"]["tdx_snapshot_id"] is None
    assert summary["artifacts"]["stockdb"] == {}
    assert summary["artifacts"]["shadow"] == {}


def test_stockdb_preflight_runs_before_any_collection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _stub_radar(monkeypatch)
    commands: list[list[str]] = []
    monkeypatch.setattr(
        pipeline,
        "_run",
        lambda cmd: commands.append(cmd) or {"cmd": cmd, "returncode": 0},
    )
    monkeypatch.setattr(
        pipeline,
        "_stockdb_preflight",
        lambda home, host, port: {
            "ok": False,
            "stockdb_home": home,
            "host": host,
            "port": port,
            "error": "StockDB endpoint unavailable",
        },
    )

    assert pipeline.main(["--date", "20261117"]) == 1

    assert commands == []
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is False
    assert summary["step"] == "stockdb_preflight"
    assert summary["steps"][0]["returncode"] == 1
    assert summary["steps"][0]["result"]["error"] == (
        "StockDB endpoint unavailable"
    )


def test_stockdb_preflight_checks_sdk_and_tcp_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "stockdb"
    missing = pipeline._stockdb_preflight(str(home), "127.0.0.1", "7899")
    assert missing["ok"] is False
    assert "StockDB SDK not found" in missing["error"]

    sdk = home / "pybao" / "stockdb.pyd"
    sdk.parent.mkdir(parents=True)
    sdk.write_bytes(b"")
    connections: list[tuple[tuple[str, int], float]] = []

    def fake_connect(address: tuple[str, int], timeout: float) -> io.StringIO:
        connections.append((address, timeout))
        return io.StringIO()

    monkeypatch.setattr(pipeline.socket, "create_connection", fake_connect)
    ready = pipeline._stockdb_preflight(str(home), "127.0.0.1", "7899")
    assert ready["ok"] is True
    assert ready["port"] == 7899
    assert connections == [(("127.0.0.1", 7899), 3.0)]

    def refuse_connect(address: tuple[str, int], timeout: float) -> io.StringIO:
        _ = (address, timeout)
        raise OSError("connection refused")

    monkeypatch.setattr(pipeline.socket, "create_connection", refuse_connect)
    unavailable = pipeline._stockdb_preflight(str(home), "127.0.0.1", "7899")
    assert unavailable["ok"] is False
    assert "start stockdb.exe" in unavailable["error"]


def test_stockdb_quality_rejection_preserves_reports_and_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _stub_radar(monkeypatch)

    def fake_run(cmd: list[str]) -> dict:
        is_stockdb = any("stockdb_theme_fund.py" in part for part in cmd)
        stdout = (
            json.dumps(
                {
                    "ok": True,
                    "gate_reasons": ["stock_coverage"],
                    "outputs": {"hotspot_evidence": "D:/reports/evidence.json"},
                }
            )
            if is_stockdb
            else ""
        )
        return {
            "cmd": cmd,
            "returncode": 2 if is_stockdb else 0,
            "stdout": stdout,
            "stderr": "",
        }

    monkeypatch.setattr(pipeline, "_run", fake_run)

    assert (
        pipeline.main(
            [
                "--date",
                "20261117",
                "--skip-sectors",
                "--skip-zt-ladder",
                "--skip-tdx-concepts",
                "--skip-fflow-hist",
            ]
        )
        == 2
    )

    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is False
    assert summary["step"] == "stockdb_theme_fund"
    assert summary["failure_kind"] == "quality_gate"
    assert summary["artifacts"]["stockdb"]["hotspot_evidence"] == (
        "D:/reports/evidence.json"
    )


def test_collection_error_is_reported_through_a_gbk_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_radar(monkeypatch)
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="gbk", errors="strict")
    stderr = io.TextIOWrapper(io.BytesIO(), encoding="gbk", errors="strict")
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    def fake_run(cmd: list[str]) -> dict:
        result = {
            "cmd": cmd,
            "returncode": 1,
            "stdout": "",
            "stderr": "upstream decode failure: \ufffd",
        }
        print(result["stderr"], file=sys.stderr)
        return result

    monkeypatch.setattr(pipeline, "_run", fake_run)

    assert pipeline.main(["--date", "20261123", "--skip-sectors"]) == 1

    stdout.flush()
    stderr.flush()
    summary = json.loads(stdout.buffer.getvalue().decode("gbk"))
    assert summary["ok"] is False
    assert summary["step"] == "em_zt_ladder"
    assert "upstream decode failure" in stderr.buffer.getvalue().decode("gbk")
