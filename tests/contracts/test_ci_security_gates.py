"""Round 1 CI security gate contracts.

These tests keep the security job enforceable: every gate must be blocking and
the SAST ruleset must live in the repository instead of depending on an
external ruleset that can change without review.

The workflow layout is tiered:
  - ``.github/workflows/pr.yml``   pull-request quality/security gates
  - ``.github/workflows/main.yml`` post-merge full suite, coverage and stress

These contracts read the tier that owns each gate, so the gates stay pinned to
a specific file instead of silently disappearing in a workflow reshuffle.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path()
PR_WORKFLOW = ROOT / ".github/workflows/pr.yml"
MAIN_WORKFLOW = ROOT / ".github/workflows/main.yml"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_ci_has_blocking_security_job_on_linux():
    workflow = _read(PR_WORKFLOW)
    match = re.search(
        r"(?ms)^  security:\n.*?runs-on:\s*ubuntu-latest\n.*?steps:",
        workflow,
    )
    assert match, "PR CI must have a security job on ubuntu-latest"
    job = workflow[match.start():]
    next_job = re.search(r"(?m)^  [a-z][a-z_-]*:$", job[1:])
    if next_job:
        job = job[:next_job.start() + 1]
    assert "continue-on-error" not in job
    assert "security/requirements-security.txt" in job


def test_ci_security_job_runs_bandit_semgrep_and_pip_audit():
    workflow = _read(PR_WORKFLOW)
    required_commands = (
        "python -m bandit -r quant deploy home tools scripts -ll",
        "semgrep scan --config security/semgrep.yml --error quant deploy home tools scripts",
        "pip-audit --strict --requirement requirements-lock.txt",
    )
    for command in required_commands:
        assert command in workflow, f"Missing blocking security gate: {command}"


def test_security_tool_requirements_are_pinned():
    requirements = _read(ROOT / "security/requirements-security.txt")
    required_tools = {"bandit", "semgrep", "pip-audit"}
    pinned = {
        match.group(1).lower()
        for match in re.finditer(r"(?m)^([A-Za-z0-9_.-]+)==", requirements)
    }
    assert required_tools <= pinned, (
        f"Security tools must be pinned with '==': {sorted(required_tools - pinned)}"
    )


def test_semgrep_uses_local_error_level_rules():
    ruleset = _read(ROOT / "security/semgrep.yml")
    required_rule_ids = {
        "python-unsafe-eval",
        "python-unsafe-pickle-loads",
        "python-shell-true",
        "python-unapproved-urlopen",
        "python-security-weak-sha1",
    }
    actual_ids = set(re.findall(r"(?m)^\s*- id:\s*([A-Za-z0-9-]+)", ruleset))
    assert required_rule_ids <= actual_ids, (
        f"Missing local semgrep rules: {sorted(required_rule_ids - actual_ids)}"
    )
    assert ruleset.count("severity: ERROR") >= len(required_rule_ids)


def test_runtime_dependency_lock_is_exact():
    lock_path = ROOT / "requirements-lock.txt"
    assert lock_path.exists(), "Round 1 requires requirements-lock.txt"
    locked_lines = [
        line.strip()
        for line in _read(lock_path).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert locked_lines, "requirements-lock.txt must not be empty"
    unpinned = [line for line in locked_lines if "==" not in line]
    assert not unpinned, f"Lock entries must use exact pins: {unpinned}"


def test_ci_pip_audit_uses_locked_requirements():
    workflow = _read(PR_WORKFLOW)
    expected = "pip-audit --strict --requirement requirements-lock.txt"
    assert expected in workflow, (
        "pip-audit must audit the locked runtime requirements file"
    )


def test_ci_test_jobs_use_locked_runtime_requirements():
    """测试 job 安装依赖时必须走 lockfile（requirements-ci.txt 引用 lock）。"""
    expected = "python -m pip install -r requirements-ci.txt"
    pr_workflow = _read(PR_WORKFLOW)
    main_workflow = _read(MAIN_WORKFLOW)
    assert expected in pr_workflow, (
        "PR quality job must install requirements-ci.txt"
    )
    assert expected in main_workflow, (
        "main test jobs must install requirements-ci.txt"
    )
    requirements = _read(ROOT / "requirements-ci.txt")
    assert "-r requirements-lock.txt" in requirements, (
        "requirements-ci.txt must include requirements-lock.txt"
    )
    assert "-r requirements.txt" not in requirements


def test_ci_enforces_frontend_interpolation_lint():
    """CI 必须运行未转义 HTML 模板值的严格扫描。"""
    workflow = _read(PR_WORKFLOW)
    expected = (
        "python tools/security_baseline.py deploy quant home scripts tools --strict"
    )
    assert expected in workflow, (
        "CI must run the strict security baseline scanner"
    )
