"""Contracts for the experimental LightGBM adapter package."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
PUBLIC_EXPORTS = {
    "LightGBMFactorRanker",
    "FeatureEngineer",
    "RollingBacktest",
    "compute_metrics",
    "RiskMonitor",
    "AIFactorMiner",
    "FACTOR_DESCRIPTIONS",
    "BenchmarkConfig",
    "BenchmarkResult",
    "run_panel_benchmark",
    "run_nested_optuna_benchmark",
    "CorrelationAwareSelector",
    "attribute_folds",
    "booster_importance",
    "summarize_importance",
    "write_challenger_report",
    "evaluate_promotion_gate",
}


def _run_python(source: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", source],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_package_import_does_not_load_lightgbm_or_adapters():
    result = _run_python(
        "import sys\n"
        "import quant.factors.mining.lightgbm\n"
        "assert 'lightgbm' not in sys.modules\n"
        "assert not any(name.startswith('quant.factors.mining.lightgbm.') "
        "for name in sys.modules)\n"
    )

    assert result.returncode == 0, result.stderr


def test_public_exports_resolve_and_are_cached():
    expected = repr(sorted(PUBLIC_EXPORTS))
    result = _run_python(
        "import quant.factors.mining.lightgbm as package\n"
        f"assert set(package.__all__) == set({expected})\n"
        "for name in package.__all__:\n"
        "    value = getattr(package, name)\n"
        "    assert package.__dict__[name] is value\n"
        "    assert getattr(package, name) is value\n"
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "name", ["LGBConfig", "TrainResult", "create_labels_from_returns"]
)
def test_removed_placeholder_exports_are_not_exposed(name):
    import quant.factors.mining.lightgbm as package

    assert name not in package.__all__
    with pytest.raises(AttributeError):
        getattr(package, name)
