"""Shared A-share LightGBM parameter contracts."""
from __future__ import annotations

from quant.ml.lgbm_ashare import (
    ASHARE_LGBM_DEFAULTS,
    as_booster_params,
    merge_ashare_defaults,
)


def test_booster_defaults_are_mapped_from_the_production_baseline():
    params = as_booster_params(merge_ashare_defaults(random_state=7))

    assert params["learning_rate"] == ASHARE_LGBM_DEFAULTS["learning_rate"]
    assert params["num_leaves"] == ASHARE_LGBM_DEFAULTS["num_leaves"]
    assert params["min_data_in_leaf"] == ASHARE_LGBM_DEFAULTS["min_child_samples"]
    assert params["feature_fraction"] == ASHARE_LGBM_DEFAULTS["colsample_bytree"]
    assert params["bagging_fraction"] == ASHARE_LGBM_DEFAULTS["subsample"]
    assert params["bagging_freq"] == 1
    assert params["lambda_l1"] == ASHARE_LGBM_DEFAULTS["reg_alpha"]
    assert params["lambda_l2"] == ASHARE_LGBM_DEFAULTS["reg_lambda"]
    assert params["seed"] == 7
    assert "n_estimators" not in params


def test_booster_overrides_do_not_mutate_the_shared_defaults():
    baseline = merge_ashare_defaults()
    overridden = as_booster_params(baseline, num_leaves=15, n_estimators=99)

    assert overridden["num_leaves"] == 15
    assert baseline == ASHARE_LGBM_DEFAULTS
    assert "n_estimators" not in overridden
