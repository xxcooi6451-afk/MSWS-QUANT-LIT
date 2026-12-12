"""Tests for ML model factor attribution (plan 4.2)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.ml.attribution import (
    default_attribution_path,
    explain_model,
    load_attribution_report,
    write_attribution_report,
)
from quant.ml.models import create_model


@pytest.fixture()
def report_dir():
    root = Path(__file__).resolve().parent / "_attribution_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _dataset(n_samples: int = 400, n_features: int = 6, seed: int = 11):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    y = 5.0 * X[:, 0] + 0.1 * X[:, 1] + rng.normal(0, 0.1, n_samples)
    names = [f"factor_{i}" for i in range(n_features)]
    return X, y, names


def test_intrinsic_attribution_ranks_signal_first():
    X, y, names = _dataset()
    model = create_model("ridge", alpha=1.0)
    model.fit(X, y)

    attribution = explain_model(
        model, pd.DataFrame(X, columns=names), method="intrinsic"
    )
    assert attribution.method == "intrinsic"
    assert attribution.n_samples == len(y)
    assert attribution.n_features == len(names)
    assert attribution.items
    assert attribution.items[0].feature == "factor_0"
    assert attribution.items[0].importance > attribution.items[-1].importance


def test_auto_uses_permutation_when_labels_present():
    X, y, names = _dataset()
    model = create_model("ridge", alpha=1.0)
    model.fit(X, y)

    attribution = explain_model(
        model, X, y, feature_names=names, method="auto", n_repeats=5
    )
    assert attribution.method == "permutation"
    assert attribution.items[0].feature == "factor_0"
    assert attribution.items[0].std >= 0.0


def test_auto_falls_back_to_intrinsic_without_labels():
    X, y, names = _dataset()
    model = create_model("ridge", alpha=1.0)
    model.fit(X, y)

    attribution = explain_model(model, X, feature_names=names)
    assert attribution.method == "intrinsic"
    assert "permutation needs labels" in (attribution.notes or "")


def test_explicit_permutation_without_labels_is_intrinsic_or_error():
    X, y, names = _dataset()
    model = create_model("ridge", alpha=1.0)
    model.fit(X, y)

    # no labels -> explicit permutation cannot run; intrinsic path still works
    attribution = explain_model(model, X, feature_names=names, method="permutation")
    assert attribution.method in {"unavailable", "intrinsic"}


def test_unknown_method_raises():
    X, y, names = _dataset()
    model = create_model("ridge")
    model.fit(X, y)
    with pytest.raises(ValueError):
        explain_model(model, X, y, feature_names=names, method="nope")


def test_feature_name_length_mismatch_raises():
    X, y, names = _dataset()
    model = create_model("ridge")
    model.fit(X, y)
    with pytest.raises(ValueError):
        explain_model(model, X, feature_names=["only_one"], method="intrinsic")


def test_report_writes_json_and_markdown(report_dir):
    X, y, names = _dataset()
    model = create_model("ridge")
    model.fit(X, y)
    attribution = explain_model(model, X, y, feature_names=names, method="auto")

    written = write_attribution_report(attribution, report_dir / "attribution.json")
    assert len(written) == 2
    payload = json.loads((report_dir / "attribution.json").read_text(encoding="utf-8"))
    assert payload["method"] == attribution.method
    assert payload["items"]
    markdown = (report_dir / "attribution.md").read_text(encoding="utf-8")
    assert "模型因子贡献归因" in markdown
    assert payload["items"][0]["feature"] in markdown


def test_default_path_and_load_report(report_dir, monkeypatch):
    monkeypatch.setenv("QUANT_FACTOR_ROOT", str(report_dir))
    assert default_attribution_path() == report_dir / "attribution.json"

    X, y, names = _dataset()
    model = create_model("ridge")
    model.fit(X, y)
    attribution = explain_model(model, X, feature_names=names, method="intrinsic")

    written = write_attribution_report(attribution)
    assert written[0] == report_dir / "attribution.json"

    payload = load_attribution_report()
    assert payload["method"] == "intrinsic"
    assert payload["generated_at"]
    assert payload["items"][0]["feature"] in names
