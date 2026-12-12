"""CI tiering contracts (plan 7.1: PR fast / main full / release)."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"

PR = WORKFLOWS / "pr.yml"
MAIN = WORKFLOWS / "main.yml"
DEPLOY = WORKFLOWS / "deploy.yml"
RELEASE = WORKFLOWS / "release.yml"
E2E = WORKFLOWS / "e2e-smoke.yml"
SUPERSEDED = ("ci.yml", "test.yml", "benchmark.yml", "secrets.yml")


def _workflow(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict), f"{path.name} is not a mapping"
    # PyYAML resolves the bare ``on:`` key to True (YAML 1.1 booleans).
    if True in payload and "on" not in payload:
        payload["on"] = payload.pop(True)
    return payload


def _job_scripts(job: dict) -> str:
    return "\n".join(
        step.get("run", "") for step in job.get("steps", []) if isinstance(step, dict)
    )


def _all_jobs(payload: dict) -> dict:
    return payload.get("jobs") or {}


# -- tier structure ----------------------------------------------------------


def test_pr_gate_contains_fast_blocking_gates():
    payload = _workflow(PR)
    assert payload["name"] == "PR Gate"
    jobs = _all_jobs(payload)
    required = {
        "secret-scan",
        "quality",
        "lint",
        "security",
        "guards",
        "contracts-coverage",
        "lockfiles",
        "performance-gate",
    }
    assert required <= set(jobs), f"missing PR jobs: {required - set(jobs)}"

    assert "pull_request" in payload["on"]
    assert "coverage" in _job_scripts(jobs["contracts-coverage"])
    assert "coverage report" in _job_scripts(jobs["contracts-coverage"])
    assert "ruff" in _job_scripts(jobs["lint"])
    assert "mypy" in _job_scripts(jobs["lint"])


def test_pr_gate_runs_the_performance_tripwire():
    """Plan 1.4: the perf smoke test must actually run in the PR tier."""
    jobs = _all_jobs(_workflow(PR))
    assert "performance-gate" in jobs, "perf gate job vanished from the PR tier"
    script = _job_scripts(jobs["performance-gate"])
    assert "tests/quant/factors/test_performance_smoke.py" in script
    assert "-m performance" in script


def test_pr_jobs_are_time_bounded_and_fast():
    jobs = _all_jobs(_workflow(PR))
    for name, job in jobs.items():
        assert job.get("runs-on"), f"{name} has no runner"
        if job.get("uses"):
            continue  # reusable workflows cannot declare timeout-minutes
        timeout = job.get("timeout-minutes")
        assert timeout, f"{name} has no timeout-minutes"
        assert timeout <= 20, f"{name} timeout {timeout} exceeds the PR budget"


def test_coverage_jobs_include_contract_and_unit_suites():
    """Existing unit tests must contribute to the enforced coverage ratchet."""
    for path, job_name in ((PR, "contracts-coverage"), (MAIN, "coverage")):
        jobs = _all_jobs(_workflow(path))
        script = _job_scripts(jobs[job_name])
        coverage_steps = [
            line.strip()
            for line in script.splitlines()
            if "python -m coverage run -m pytest" in line
        ]
        assert len(coverage_steps) == 1
        assert "tests/contracts tests/quant" in coverage_steps[0]


def test_pr_gate_does_not_run_the_full_suite():
    """The full non-stress suite belongs to the main tier only."""
    for path in (PR, MAIN):
        scripts = "\n".join(_job_scripts(job) for job in _all_jobs(_workflow(path)).values())
        if path is PR:
            assert '-m "not stress"' not in scripts
        else:
            assert '-m "not stress"' in scripts


def test_main_tier_runs_full_stress_and_benchmarks():
    payload = _workflow(MAIN)
    assert payload["name"] == "Main"
    jobs = _all_jobs(payload)
    required = {"secret-scan", "full-tests", "coverage", "stress", "slow-tests", "benchmarks"}
    assert required <= set(jobs), f"missing main jobs: {required - set(jobs)}"

    full = _job_scripts(jobs["full-tests"])
    assert "-m \"not stress\"" in full
    assert "junitxml" in full

    stress = _job_scripts(jobs["stress"])
    assert "tests/stress" in stress
    assert "benchmark-compare" in stress

    benchmarks = _job_scripts(jobs["benchmarks"])
    assert "benchmark-only" in benchmarks


def test_main_tier_has_push_schedule_and_manual_triggers():
    triggers = _workflow(MAIN)["on"]
    assert "push" in triggers
    branches = triggers["push"]["branches"]
    assert {"main", "master"} <= set(branches)
    assert "schedule" in triggers
    assert "workflow_dispatch" in triggers


# -- merge completeness ------------------------------------------------------


def test_superseded_workflows_are_removed():
    for name in SUPERSEDED:
        assert not (WORKFLOWS / name).exists(), f"{name} should be absorbed by pr/main"


def test_release_tier_keeps_container_and_package_pipelines():
    deploy_text = DEPLOY.read_text(encoding="utf-8")
    assert "sbom" in deploy_text.lower()
    assert "cosign" in deploy_text.lower()
    assert "smoke" in deploy_text.lower()

    release = _workflow(RELEASE)
    assert "publish" in RELEASE.read_text(encoding="utf-8").lower()
    assert _all_jobs(release)


def test_ancillary_container_smoke_workflow_remains():
    assert E2E.exists()
    payload = _workflow(E2E)
    assert _all_jobs(payload)


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")))
def test_every_workflow_parses_and_has_jobs(path):
    payload = _workflow(path)
    assert payload.get("name"), f"{path.name} has no name"
    assert _all_jobs(payload), f"{path.name} has no jobs"
    for job_name, job in _all_jobs(payload).items():
        assert job.get("runs-on") or job.get("uses"), (
            f"{path.name}:{job_name} has neither runner nor reusable workflow"
        )
        if job.get("uses"):
            continue  # reusable workflow call jobs cannot set timeout-minutes
        assert job.get("timeout-minutes"), f"{path.name}:{job_name} has no timeout"
