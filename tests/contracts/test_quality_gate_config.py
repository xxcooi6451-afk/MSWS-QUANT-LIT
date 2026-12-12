from __future__ import annotations

import configparser
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Plan 7.1 split the old ci.yml / test.yml into the pr/main tiers.
CI_WORKFLOW = ROOT / ".github" / "workflows" / "pr.yml"
TEST_WORKFLOW = ROOT / ".github" / "workflows" / "pr.yml"
MYPY_CONFIG = ROOT / "mypy.ini"
PYPROJECT = ROOT / "pyproject.toml"


def test_static_type_gate_is_configured_and_blocking():
    config = configparser.ConfigParser()
    config.read(MYPY_CONFIG, encoding="utf-8")

    assert config.getboolean("mypy", "strict")
    assert config.get("mypy", "python_version") == "3.12"
    assert "python -m mypy --config-file mypy.ini" in CI_WORKFLOW.read_text(
        encoding="utf-8"
    )


def test_coverage_gate_is_configured_and_blocking():
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    workflow = TEST_WORKFLOW.read_text(encoding="utf-8")

    assert config["tool"]["coverage"]["run"]["source"] == ["quant"]

    floor = config["tool"]["coverage"]["report"]["fail_under"]
    # Ratcheting gate: starts at the measured floor and ramps toward 80%.
    assert isinstance(floor, int)
    assert 0 < floor <= 80

    # Blocking gate: coverage run followed by coverage report, where the
    # report step enforces [tool.coverage.report].fail_under from pyproject.
    assert "python -m coverage run -m pytest" in workflow
    assert "python -m coverage report" in workflow
    assert "--cov-fail-under" not in workflow


def test_ci_has_blocking_quality_gate_job():
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")

    assert "  quality:" in workflow
    assert "python tools/code_quality_gate.py" in workflow
