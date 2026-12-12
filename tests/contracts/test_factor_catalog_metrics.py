"""Factor catalog / detail / leaderboard metric and sorting contracts."""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.data.factor_store import store_factor
from quant.services.factor_catalog import (
    factor_detail,
    list_factor_catalog,
    list_factor_leaderboard,
)
from quant.services.factor_mining import _formula, build_candidate_operators

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def scoped_factor_root():
    """Repo-local, gitignored temp factor root (tmp_path is unusable in sandbox)."""
    root = REPO_ROOT / "data" / f"_test_catalog_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _flat_frame(rows: int = 20, cols: tuple[str, ...] = ("s1", "s2", "s3")):
    dates = pd.date_range("2025-01-01", periods=rows, freq="B")
    return pd.DataFrame(
        np.arange(float(rows * len(cols))).reshape(rows, len(cols)),
        index=dates,
        columns=list(cols),
    )


def test_generated_formula_placeholder_does_not_corrupt_words():
    formulas = {
        spec.name: _formula(spec) for spec in build_candidate_operators(window_step=20)
    }
    assert formulas
    for name, expr in formulas.items():
        assert "rolli" not in expr or "rolling_" in expr, f"{name}: {expr}"
        assert "pct_cha" not in expr or "pct_change" in expr, f"{name}: {expr}"

    for name, expected in (
        ("reversal_20", "-pct_change(close, 20)"),
        ("volatility_20", "rolling_std(pct_change(close, 1), 20)"),
        ("vp_corr_20", "rolling_corr(close, volume, 20)"),
    ):
        if name in formulas:
            assert formulas[name] == expected, name


def test_catalog_and_detail_expose_nested_metrics(scoped_factor_root):
    store_factor(
        "generated",
        "probe_factor",
        _flat_frame(),
        meta={
            "formula": "close_t / close_{t-20} - 1",
            "code": "def compute(panel):\n    return panel['close']\n",
            "effectiveness": "watch",
            "metrics": {
                "factor_name": "probe_factor",
                "icir": 0.42,
                "ic_mean": 0.051,
                "turnover": 0.3,
                "composite_score": 61.5,
            },
        },
        root=scoped_factor_root,
    )

    catalog = list_factor_catalog(category="generated", root=scoped_factor_root)
    entry = next(f for f in catalog["factors"] if f["id"] == "generated/probe_factor")
    assert entry["metrics"]["icir"] == 0.42
    assert entry["metrics"]["ic_mean"] == 0.051
    assert entry["metrics"]["composite_score"] == 61.5
    assert entry["metrics"]["factor_name"] == "probe_factor"
    assert entry["score"] == 61.5

    detail = factor_detail("generated/probe_factor", root=scoped_factor_root)
    assert detail["metrics"]["factor_name"] == "probe_factor"
    assert detail["metrics"]["icir"] == 0.42
    assert "def compute(panel):" in detail["code"]
    assert detail["effectiveness"] == "watch"


def test_leaderboard_sorts_descending_and_supports_half_life(scoped_factor_root):
    for name, score, half_life in (
        ("low", 10.0, 5),
        ("high", 90.0, 20),
        ("mid", 50.0, 1),
    ):
        store_factor(
            "generated",
            name,
            _flat_frame(),
            meta={
                "formula": name,
                "effectiveness": "watch",
                "decay": {"half_life_days": half_life},
                "metrics": {"factor_name": name, "composite_score": score},
            },
            root=scoped_factor_root,
        )

    ours = {"low", "high", "mid"}

    by_score = list_factor_leaderboard(root=scoped_factor_root, sort_by="composite_score")
    names = [e["name"] for e in by_score["factors"] if e["name"] in ours]
    assert names == ["high", "mid", "low"]

    by_half_life = list_factor_leaderboard(root=scoped_factor_root, sort_by="half_life")
    names = [e["name"] for e in by_half_life["factors"] if e["name"] in ours]
    assert names == ["high", "low", "mid"]

    ascending = list_factor_leaderboard(root=scoped_factor_root, sort_by="-score")
    names = [e["name"] for e in ascending["factors"] if e["name"] in ours]
    assert names == ["low", "mid", "high"]
