"""A-share oriented LightGBM defaults & Optuna search bounds.

Absorbed from lightgbm_quant_2026 reference (community-tuned ranges).
These are baselines for experiments — always validate with purged CV / DSR,
do not treat as proven optima.
"""
from __future__ import annotations

from typing import Any, Final

# sklearn / LGBMRegressor-friendly names (maps from raw lgb train keys).
ASHARE_LGBM_DEFAULTS: Final[dict[str, Any]] = {
    "n_estimators": 500,
    "learning_rate": 0.05,       # community band ~0.03–0.07
    "num_leaves": 31,            # avoid 255-style overfit on A-share cross-section
    "max_depth": 8,
    "min_child_samples": 20,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

# Optuna suggest ranges (caller supplies trial.suggest_*).
ASHARE_LGBM_OPTUNA_SPACE: Final[dict[str, tuple[Any, Any]]] = {
    "learning_rate": (0.03, 0.07),
    "num_leaves": (15, 63),
    "max_depth": (4, 10),
    "min_child_samples": (10, 50),
    "subsample": (0.7, 1.0),
    "colsample_bytree": (0.6, 1.0),
    "reg_alpha": (0.0, 1.0),
    "reg_lambda": (0.1, 5.0),
}

_SKLEARN_TO_BOOSTER: Final[dict[str, str]] = {
    "min_child_samples": "min_data_in_leaf",
    "subsample": "bagging_fraction",
    "colsample_bytree": "feature_fraction",
    "reg_alpha": "lambda_l1",
    "reg_lambda": "lambda_l2",
    "random_state": "seed",
}


def merge_ashare_defaults(**overrides: Any) -> dict[str, Any]:
    out = dict(ASHARE_LGBM_DEFAULTS)
    out.update(overrides)
    return out


def as_booster_params(
    params: dict[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Translate sklearn-style parameters to ``lightgbm.train`` names.

    Tree-count is deliberately excluded: Booster training controls it through
    ``num_boost_round`` and early stopping. Unknown LightGBM options pass
    through unchanged so device and objective-specific settings remain usable.
    """
    source = merge_ashare_defaults() if params is None else dict(params)
    source.update(overrides)
    translated = {
        _SKLEARN_TO_BOOSTER.get(key, key): value
        for key, value in source.items()
        if key != "n_estimators"
    }
    if "bagging_fraction" in translated:
        translated.setdefault("bagging_freq", 1)
    return translated


def suggest_ashare_params(trial: Any) -> dict[str, Any]:
    """Build a param dict from an Optuna trial (optional dependency)."""
    return {
        "learning_rate": trial.suggest_float(
            "learning_rate", *ASHARE_LGBM_OPTUNA_SPACE["learning_rate"], log=True),
        "num_leaves": trial.suggest_int(
            "num_leaves", *ASHARE_LGBM_OPTUNA_SPACE["num_leaves"]),
        "max_depth": trial.suggest_int(
            "max_depth", *ASHARE_LGBM_OPTUNA_SPACE["max_depth"]),
        "min_child_samples": trial.suggest_int(
            "min_child_samples", *ASHARE_LGBM_OPTUNA_SPACE["min_child_samples"]),
        "subsample": trial.suggest_float(
            "subsample", *ASHARE_LGBM_OPTUNA_SPACE["subsample"]),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", *ASHARE_LGBM_OPTUNA_SPACE["colsample_bytree"]),
        "reg_alpha": trial.suggest_float(
            "reg_alpha", *ASHARE_LGBM_OPTUNA_SPACE["reg_alpha"]),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", *ASHARE_LGBM_OPTUNA_SPACE["reg_lambda"]),
    }


__all__ = [
    "ASHARE_LGBM_DEFAULTS",
    "ASHARE_LGBM_OPTUNA_SPACE",
    "merge_ashare_defaults",
    "as_booster_params",
    "suggest_ashare_params",
]
