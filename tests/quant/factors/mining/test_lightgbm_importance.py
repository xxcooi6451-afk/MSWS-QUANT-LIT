"""Cross-fold feature attribution and stability tests."""

import numpy as np
import pandas as pd

from quant.factors.mining.lightgbm.importance import (
    attribute_folds,
    booster_importance,
    summarize_importance,
)
from quant.ml.models import RidgeModel


class _Booster:
    def feature_name(self):
        return ["a", "b"]

    def feature_importance(self, importance_type="gain"):
        return np.array([3.0, 1.0]) if importance_type == "gain" else np.array([4, 2])


def test_booster_importance_has_explicit_gain_and_split_columns():
    report = booster_importance(_Booster())

    assert list(report.columns) == ["feature", "gain", "split", "gain_norm"]
    assert report["gain_norm"].sum() == 1
    assert report.iloc[0]["feature"] == "a"


def test_booster_importance_handles_an_unfitted_or_zero_gain_model():
    class ZeroBooster(_Booster):
        def feature_importance(self, _importance_type="gain"):
            return np.array([0.0, 0.0])

    report = booster_importance(ZeroBooster())

    assert report["gain_norm"].eq(0).all()
    assert np.isfinite(report["gain_norm"]).all()


def test_cross_fold_summary_reports_selection_and_rank_stability():
    folds = pd.DataFrame([
        {"fold": 0, "feature": "a", "importance": 0.8},
        {"fold": 0, "feature": "b", "importance": 0.2},
        {"fold": 1, "feature": "a", "importance": 0.6},
        {"fold": 1, "feature": "b", "importance": 0.4},
    ])

    summary = summarize_importance(folds)

    assert summary.loc["a", "selection_frequency"] == 1
    assert summary.loc["a", "rank_std"] == 0
    assert summary.loc["a", "mean_importance"] == 0.7
    assert not summary["causal_claim"].any()


def test_permutation_attribution_reuses_the_shared_ml_implementation():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(40, 2)), columns=["signal", "noise"])
    y = 2 * X["signal"].to_numpy() + rng.normal(scale=0.01, size=40)
    model = RidgeModel().fit(X.to_numpy(), y)

    report = attribute_folds(
        [(0, model, X, y)], method="permutation", n_repeats=2,
    )

    assert report["feature"].tolist()[0] == "signal"
    assert report["method"].eq("permutation").all()
