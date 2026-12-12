"""Exercise the factor-model zoo in factors_zoo/evaluation/ml_models.py.

That module is 350 lines with no production caller (the dead-code audit flags it
as ``no-reference``), so none of it was ever executed. With lightgbm and xgboost
now installed, this drives the three model implementations, the training
wrapper, the purged CV and the optional-SHAP guard.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quant.factors_zoo.evaluation import ml_models as zoo


def _data(n_samples: int = 240, n_features: int = 5, seed: int = 3):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(
        rng.randn(n_samples, n_features),
        columns=["f%d" % i for i in range(n_features)])
    y = pd.Series(
        X["f0"] * 1.4 - X["f1"] * 0.6 + rng.randn(n_samples) * 0.05,
        index=X.index)
    return X, y


@pytest.mark.parametrize("kind", ["ridge", "lightgbm", "xgboost"])
def test_models_fit_and_predict(kind):
    X, y = _data()
    params = {} if kind == "ridge" else {"n_estimators": 10}
    model = zoo.create_model(kind, **params)

    result = zoo.train_factor_model(
        model, X.iloc[:160], y.iloc[:160], X.iloc[160:], y.iloc[160:])

    assert result.model_name
    assert np.isfinite(result.train_score)
    assert result.val_score is not None and np.isfinite(result.val_score)
    assert isinstance(result.feature_importance, dict)
    assert len(result.predictions) == 160


def test_models_declare_their_availability():
    if importlib.util.find_spec("lightgbm") is not None:
        assert zoo.LIGHTGBM_AVAILABLE is True
    if importlib.util.find_spec("xgboost") is not None:
        assert zoo.XGBOOST_AVAILABLE is True


def test_purged_kfold_cv_returns_per_fold_scores():
    X, y = _data()
    model = zoo.create_model("ridge")

    cv = zoo.purged_kfold_cv(model, X, y, n_splits=3, purge_gap=3)

    assert cv.fold_scores, "expected at least one scored fold"
    assert all(np.isfinite(s) for s in cv.fold_scores)


def test_shap_is_optional_and_reports_absence():
    X, y = _data()
    model = zoo.create_model("ridge")
    zoo.train_factor_model(model, X, y)

    out = zoo.compute_shap_values(model, X)

    if importlib.util.find_spec("shap") is None:
        assert out is None
    else:  # pragma: no cover - shap is not installed in this environment
        assert "shap_values" in out or "error" in out


def test_model_metrics_are_empty_before_fitting():
    model = zoo.create_model("ridge")
    assert model.get_feature_importance() == {}
    with pytest.raises(ValueError):
        model.predict(pd.DataFrame({"f0": [1.0]}))


def test_unknown_model_type_is_rejected():
    with pytest.raises(ValueError, match="Unknown model type"):
        zoo.create_model("nope")
