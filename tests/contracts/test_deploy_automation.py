"""Contract tests for the one-command deploy chain and rollback (plan 5.1)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.deploy.deploy import build_plan, build_rollback_plan

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "scripts" / "deploy" / "smoke.py"
DEPLOY = ROOT / "scripts" / "deploy" / "deploy.py"
MIGRATE = ROOT / "scripts" / "deploy" / "migrate.py"


def _run(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


# -- deploy plan -------------------------------------------------------------


def test_plan_has_build_migrate_rollout_smoke_order():
    plan = build_plan("staging")
    assert [step["name"] for step in plan["steps"]] == [
        "build",
        "migrate",
        "rollout",
        "smoke",
    ]
    assert plan["rollback"]["name"] == "rollback"
    assert (ROOT / plan["values_file"]).exists()


@pytest.mark.parametrize("env", ["staging", "production"])
def test_plan_references_existing_scripts(env):
    plan = build_plan(env)
    joined = " ".join(" ".join(step["cmd"]) for step in plan["steps"])
    assert "scripts/deploy/smoke.py" in joined
    assert "scripts/deploy/migrate.py" in joined
    assert SMOKE.exists() and MIGRATE.exists()
    assert "helm" in joined and "upgrade" in joined


def test_plan_rejects_unknown_env():
    with pytest.raises(ValueError):
        build_plan("qa")


def test_rollback_plan_only_restores_and_verifies():
    plan = build_rollback_plan("production", namespace="vibe-trading")
    assert [step["name"] for step in plan["steps"]] == ["rollback", "smoke"]
    rollback_cmd = plan["steps"][0]["cmd"]
    assert rollback_cmd[:2] == ["helm", "rollback"]
    assert "vibe-trading" in rollback_cmd


def test_deploy_cli_dry_run_emits_json():
    result = _run(str(DEPLOY), "--env", "staging", "--dry-run")
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["env"] == "staging"
    assert [step["name"] for step in plan["steps"]][-1] == "smoke"


def test_migrate_cli_is_a_safe_noop_without_tooling():
    result = _run(str(MIGRATE), "--env", "staging", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "action=" in result.stdout


# -- canary ------------------------------------------------------------------


def test_canary_plan_enables_rollouts_and_tracks_promotion():
    plan = build_plan("staging", canary=True)
    rollout_step = next(step for step in plan["steps"] if step["name"] == "rollout")
    assert "--set" in rollout_step["cmd"]
    assert "rollout.enabled=true" in rollout_step["cmd"]

    names = [step["name"] for step in plan["steps"]]
    assert names == ["build", "migrate", "rollout", "canary-status", "smoke"]
    assert plan["abort"]["cmd"][:4] == ["kubectl", "argo", "rollouts", "abort"]
    assert plan["canary"] is True


def test_plain_plan_stays_canary_free():
    plan = build_plan("staging")
    assert plan["canary"] is False
    assert "abort" not in plan
    assert [step["name"] for step in plan["steps"]] == [
        "build", "migrate", "rollout", "smoke",
    ]


def test_canary_rollback_plan_aborts_before_rolling_back():
    plan = build_rollback_plan("production", canary=True)
    assert [step["name"] for step in plan["steps"]] == [
        "canary-abort", "rollback", "smoke",
    ]
    assert plan["steps"][0]["cmd"][:4] == ["kubectl", "argo", "rollouts", "abort"]


def test_deploy_cli_canary_dry_run():
    result = _run(str(DEPLOY), "--env", "staging", "--canary", "--dry-run")
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["canary"] is True
    assert "canary-status" in [step["name"] for step in plan["steps"]]


# -- smoke script ------------------------------------------------------------


class _HealthHandler(BaseHTTPRequestHandler):
    status_code = 200
    body = b'{"ok": true, "version": "test"}'

    def do_GET(self):  # noqa: N802 - http.server API
        self.send_response(self.status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):  # silence test output
        return


class _Server:
    def __init__(self, status_code: int, body: bytes):
        handler = type(
            "_Handler",
            (_HealthHandler,),
            {"status_code": status_code, "body": body},
        )
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def test_smoke_script_passes_on_healthy_endpoint():
    with _Server(200, b'{"ok": true}') as url:
        result = _run(
            str(SMOKE), "--url", url, "--timeout", "5", "--interval", "0.1"
        )
    assert result.returncode == 0, result.stderr
    assert "ready" in result.stdout


def test_smoke_script_accepts_status_healthy_payload():
    with _Server(200, b'{"status": "healthy"}') as url:
        result = _run(
            str(SMOKE), "--url", url, "--timeout", "5", "--interval", "0.1"
        )
    assert result.returncode == 0, result.stderr


def test_smoke_script_fails_on_unhealthy_endpoint():
    with _Server(500, b'{"ok": false}') as url:
        result = _run(
            str(SMOKE), "--url", url, "--timeout", "1", "--interval", "0.1"
        )
    assert result.returncode == 1
    assert "FAILED" in result.stderr


def test_smoke_script_fails_when_not_ready_flag():
    with _Server(200, b'{"ok": false}') as url:
        result = _run(
            str(SMOKE), "--url", url, "--timeout", "1", "--interval", "0.1"
        )
    assert result.returncode == 1


# -- make targets / docs -----------------------------------------------------


def test_makefile_exposes_deploy_targets():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("deploy:", "deploy-check:", "smoke:", "rollback:"):
        assert target in text, f"missing make target {target}"
    assert "scripts/deploy/deploy.py" in text
    assert "scripts/deploy/smoke.py" in text


def test_runbook_documents_rollback():
    text = (ROOT / "docs" / "RUNBOOK.md").read_text(encoding="utf-8")
    assert "## Rollback" in text
    for needle in ("helm rollback", "scripts/restore.sh", "make smoke"):
        assert needle in text, f"RUNBOOK missing rollback detail: {needle}"
