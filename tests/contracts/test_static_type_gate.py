"""12-10: blocking static type gate for core quant modules."""
from __future__ import annotations

import configparser
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MYPY_CONFIG = ROOT / "mypy.ini"
# The fast PR tier (plan 7.1 split the old monolithic ci.yml into pr/main).
CI_WORKFLOW = ROOT / ".github/workflows/pr.yml"
EXPECTED_TARGETS = {
    "quant/engine_v2.py",
    "quant/data/contract.py",
    "quant/data/contract_adapter.py",
    "quant/data/_envfile.py",
    "quant/data/registry.py",
    "quant/data/providers/base.py",
    "quant/data/providers/akshare.py",
    "quant/data/providers/rds.py",
    "quant/common/metrics.py",
    "quant/ledger/ledger.py",
    "quant/ledger/port.py",
    "quant/ledger/position.py",
    "quant/backtest/wf_visualizer.py",
    "quant/backtest/mfa_report.py",
    "quant/store",
}


def test_ci_requirements_include_mypy():
    requirements = (ROOT / "requirements-ci.txt").read_text(encoding="utf-8")

    assert any(line.startswith("mypy==") for line in requirements.splitlines()), (
        "mypy must be pinned exactly in requirements-ci.txt"
    )


def test_mypy_config_is_strict_and_scoped_to_core_modules():
    assert MYPY_CONFIG.exists(), "mypy.ini is missing"

    config = configparser.ConfigParser()
    config.read(MYPY_CONFIG, encoding="utf-8")
    assert config.has_section("mypy")
    assert config.getboolean("mypy", "strict")

    configured_files = [item.strip() for item in config.get("mypy", "files").split(",")]
    assert set(configured_files) == EXPECTED_TARGETS
    assert config.get("mypy", "python_version") == "3.12"
    assert config.get("mypy", "follow_imports") == "skip"


def test_ci_fast_job_blocks_on_static_type_check():
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")

    assert "Run mypy" in workflow
    assert "python -m mypy --config-file mypy.ini" in workflow


def test_core_modules_pass_strict_mypy():
    completed = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", str(MYPY_CONFIG)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    assert completed.returncode == 0, (
        "strict mypy failed:\n"
        f"{completed.stdout}\n{completed.stderr}"
    )
