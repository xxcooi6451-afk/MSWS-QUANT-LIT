"""Round 11 CI 与基线可信度契约。"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path()


def _package_names(text: str, root: Path = ROOT) -> set[str]:
    names = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-r "):
            included = root / line[3:].strip()
            names.extend(_package_names(included.read_text(encoding="utf-8"), root))
            continue
        match = re.match(r"([A-Za-z0-9_.-]+)", line)
        if match:
            names.append(match.group(1).lower())
    return set(names)


def test_ci_requirements_cover_runtime_requirements():
    runtime = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    ci = (ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
    missing = _package_names(runtime) - _package_names(ci) - {"openai"}
    assert not missing, f"requirements-ci.txt 缺运行时依赖: {sorted(missing)}"


def test_unit_and_coverage_jobs_install_ci_requirements():
    workflow = (ROOT / ".github/workflows/main.yml").read_text(encoding="utf-8")
    assert workflow.count("pip install -r requirements-ci.txt") >= 2, (
        "unit-tests 与 coverage job 必须安装 requirements-ci.txt"
    )


def test_pytest_documentation_matches_enforced_coverage_threshold():
    """Coverage gate is a ratchet: the floor lives in pyproject only.

    The blocking threshold is enforced by ``coverage report`` reading
    ``[tool.coverage.report].fail_under``; the workflow must not hard-code a
    numeric threshold so the ratchet has a single source of truth.
    """
    import tomllib

    pytest_ini = (ROOT / "pytest.ini").read_text(encoding="utf-8")
    workflow = (ROOT / ".github/workflows/main.yml").read_text(encoding="utf-8")
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    floor = cfg["tool"]["coverage"]["report"]["fail_under"]

    assert "python -m coverage run -m pytest" in workflow
    assert "python -m coverage report" in workflow
    assert "--cov-fail-under" not in workflow
    assert "--cov-fail-under" not in pytest_ini
    # Threshold must not be duplicated in the workflow or pytest.ini.
    assert "--fail-under" not in workflow
    assert "--fail-under" not in pytest_ini
    # Ratchet floor must be a real, sane percentage with 80 as the target.
    assert isinstance(floor, int)
    assert 0 < floor <= 80


def test_performance_and_golden_baselines_use_python_3_12():
    baseline = json.loads((ROOT / "benchmarks/baseline.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "tests/golden/golden_manifest.json").read_text(encoding="utf-8"))
    assert baseline["machine_info"]["python_version"].startswith("3.12.")
    assert baseline["commit_info"]["dirty"] is False
    assert manifest["python_version"].startswith("3.12.")
