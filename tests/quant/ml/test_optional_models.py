"""The optional LightGBM / XGBoost models must actually run once installed.

Both are only registered when their library imports, so a registration-only
check would still pass if ``fit`` / ``predict`` were broken. These tests drive
the real path with tiny estimators over a near-linear synthetic target.
"""

import importlib.util

import numpy as np
import pytest

from quant.ml.lgbm_ashare import ASHARE_LGBM_DEFAULTS
from quant.ml.models import available_models, create_model


def _dataset(n_samples: int = 200, n_features: int = 6, seed: int = 0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    y = X[:, 0] * 1.5 - X[:, 1] * 0.7 + rng.randn(n_samples) * 0.05
    return X, y


@pytest.mark.skipif(
    importlib.util.find_spec("lightgbm") is None, reason="lightgbm not installed")
def test_lightgbm_model_fits_and_predicts():
    X, y = _dataset()
    model = create_model("lightgbm", n_estimators=10)

    out = model.fit_predict(X, y, X)

    assert out.shape == y.shape
    assert np.isfinite(out).all()
    assert np.corrcoef(out, y)[0, 1] > 0.5


@pytest.mark.skipif(
    importlib.util.find_spec("xgboost") is None, reason="xgboost not installed")
def test_xgboost_model_fits_and_predicts():
    X, y = _dataset()
    model = create_model("xgboost", n_estimators=10)

    out = model.fit_predict(X, y, X)

    assert out.shape == y.shape
    assert np.isfinite(out).all()
    assert np.corrcoef(out, y)[0, 1] > 0.5


def test_registry_exposes_optional_models_when_importable():
    names = available_models()
    if importlib.util.find_spec("lightgbm") is not None:
        assert "lightgbm" in names
    if importlib.util.find_spec("xgboost") is not None:
        assert "xgboost" in names


@pytest.mark.skipif(
    importlib.util.find_spec("lightgbm") is None, reason="lightgbm not installed")
def test_lightgbm_model_uses_the_shared_ashare_defaults():
    model = create_model("lightgbm", n_estimators=10)

    params = model._model.get_params()
    assert params["n_estimators"] == 10
    for key, value in ASHARE_LGBM_DEFAULTS.items():
        if key != "n_estimators":
            assert params[key] == value
