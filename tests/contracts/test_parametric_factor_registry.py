from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.parametric import FactorSpec, build_factor
from quant.factors_zoo.zoo.qlib158.generated import FACTORS

QLIB_DIR = (
    Path(__file__).resolve().parents[2]
    / "quant"
    / "factors_zoo"
    / "zoo"
    / "qlib158"
)


def test_qlib_factor_registry_is_generated():
    assert len(FACTORS) == 154


def test_window_factor_has_stable_id_and_metadata():
    factor = FACTORS["MA5"]

    assert factor.factor_id == "MA5"
    assert factor.metadata["family"] == "MA"
    assert factor.metadata["window"] == 5
    assert factor.metadata["id"] == "qlib158_ma5"
    assert callable(factor.compute)


def test_parametric_factory_creates_factor():
    def compute(_panel):
        return pd.DataFrame()

    spec = FactorSpec(
        family="MA",
        window=10,
        description="10-day moving average",
        operator=compute,
        columns_required=("close",),
    )
    factor = build_factor(spec)

    assert factor.factor_id == "MA10"
    assert factor.metadata["window"] == 10
    assert factor.metadata["columns_required"] == ["close"]


def _sample_panel() -> dict[str, pd.DataFrame]:
    rows = 65
    columns = ["SH600000", "SZ000001"]
    index = pd.date_range("2026-01-01", periods=rows, freq="D")
    base = np.arange(rows, dtype=float)
    values = {
        "open": 100 + base * 0.4 + np.sin(base / 3.0) * 2.0,
        "high": 103 + base * 0.4 + np.cos(base / 4.0) * 2.0,
        "low": 97 + base * 0.4 - np.cos(base / 5.0) * 2.0,
        "close": 101 + base * 0.4 + np.sin(base / 4.0) * 2.0,
        "volume": 1_000 + base * 10 + np.sin(base / 2.0) * 100,
    }
    return {
        name: pd.DataFrame(
            value[:, None].repeat(2, axis=1), index=index, columns=columns
        )
        for name, value in values.items()
    }


def test_generated_factors_match_legacy_compute_results():
    panel = _sample_panel()

    for path in sorted(QLIB_DIR.glob("*.py")):
        if path.stem.startswith("_") or path.stem == "generated":
            continue
        module = importlib.import_module(
            f"quant.factors_zoo.zoo.qlib158.{path.stem}"
        )
        factor = FACTORS[path.stem.upper()]
        try:
            pd.testing.assert_frame_equal(module.compute(panel), factor.compute(panel))
        except AssertionError as exc:
            raise AssertionError(f"factor mismatch: {path.stem}") from exc


@pytest.mark.parametrize(
    "module_name,factor_id",
    [
        ("ma5", "MA5"),
        ("std20", "STD20"),
        ("rsv60", "RSV60"),
        ("kmid", "KMID"),
        ("ksft2", "KSFT2"),
    ],
)
def test_old_import_paths_are_compatibility_aliases(module_name, factor_id):
    module = importlib.import_module(
        f"quant.factors_zoo.zoo.qlib158.{module_name}"
    )
    generated = FACTORS[factor_id]

    assert module.compute is generated.compute
    assert module.__alpha_meta__["id"] == generated.metadata["id"]
