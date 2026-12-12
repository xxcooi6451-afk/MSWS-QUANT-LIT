""" "ML-based Factor Models (LightGBM, XGBoost, Linear).

Reference: Qlib model module, LightGBM/XGBoost official docs.
Provides unified interface for tree-based and linear models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    lgb = None

try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    xgb = None

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    shap = None


@dataclass(frozen=True)
class ModelResult:
    model_name: str
    train_score: float
    val_score: float
    test_score: float | None
    feature_importance: dict[str, float]
    predictions: pd.Series
    model: Any


@dataclass(frozen=True)
class CVResult:
    model_name: str
    fold_scores: list[float]
    mean_score: float
    std_score: float
    best_params: dict
    feature_importance: dict[str, float]


class FactorModel(ABC):
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> FactorModel:
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pass

    @abstractmethod
    def get_feature_importance(self) -> dict[str, float]:
        pass

    @abstractmethod
    def get_params(self) -> dict:
        pass

    @abstractmethod
    def set_params(self, **params) -> FactorModel:
        pass


class LightGBMFactorModel(FactorModel):
    def __init__(
        self,
        n_estimators: int | None = None,
        learning_rate: float | None = None,
        max_depth: int | None = None,
        num_leaves: int | None = None,
        min_child_samples: int | None = None,
        subsample: float | None = None,
        colsample_bytree: float | None = None,
        reg_alpha: float | None = None,
        reg_lambda: float | None = None,
        random_state: int | None = None,
        n_jobs: int | None = None,
        verbose: int | None = None,
    ):
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed. Run: pip install lightgbm")

        import importlib

        merge_ashare_defaults = importlib.import_module(
            "quant.ml.lgbm_ashare"
        ).merge_ashare_defaults

        overrides = {
            k: v
            for k, v in {
                "n_estimators": n_estimators,
                "learning_rate": learning_rate,
                "max_depth": max_depth,
                "num_leaves": num_leaves,
                "min_child_samples": min_child_samples,
                "subsample": subsample,
                "colsample_bytree": colsample_bytree,
                "reg_alpha": reg_alpha,
                "reg_lambda": reg_lambda,
                "random_state": random_state,
                "n_jobs": n_jobs,
                "verbose": verbose,
            }.items()
            if v is not None
        }
        base = merge_ashare_defaults(**overrides)
        self.params = {
            **base,
            "objective": "regression",
            "metric": "rmse",
        }
        self.model: lgb.LGBMRegressor | None = None
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> LightGBMFactorModel:
        self.feature_names = list(X.columns)

        eval_set = kwargs.get("eval_set")
        early_stopping = kwargs.get("early_stopping_rounds", 50)

        self.model = lgb.LGBMRegressor(**self.params)
        fit_kwargs = {}
        if eval_set:
            fit_kwargs["eval_set"] = eval_set
            fit_kwargs["eval_metric"] = "rmse"
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(early_stopping),
                lgb.log_evaluation(0),
            ]

        self.model.fit(X, y, **fit_kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)

    def get_feature_importance(self) -> dict[str, float]:
        if self.model is None:
            return {}
        importance = self.model.feature_importances_
        return dict(zip(self.feature_names, importance, strict=False))

    def get_params(self) -> dict:
        return self.params.copy()

    def set_params(self, **params) -> LightGBMFactorModel:
        self.params.update(params)
        return self


class XGBoostFactorModel(FactorModel):
    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        min_child_weight: int = 1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
        verbosity: int = 0,
    ):
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not installed. Run: pip install xgboost")

        self.params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "verbosity": verbosity,
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
        }
        self.model: xgb.XGBRegressor | None = None
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> XGBoostFactorModel:
        self.feature_names = list(X.columns)

        eval_set = kwargs.get("eval_set")
        early_stopping = kwargs.get("early_stopping_rounds", 50)

        # xgboost >= 2.0 moved ``early_stopping_rounds`` to the constructor;
        # passing it to ``fit`` raises TypeError on 3.x.
        params = dict(self.params)
        if eval_set:
            params["early_stopping_rounds"] = early_stopping
        self.model = xgb.XGBRegressor(**params)

        if eval_set:
            self.model.fit(X, y, eval_set=eval_set, verbose=False)
        else:
            self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)

    def get_feature_importance(self) -> dict[str, float]:
        if self.model is None:
            return {}
        importance = self.model.feature_importances_
        return dict(zip(self.feature_names, importance, strict=False))

    def get_params(self) -> dict:
        return self.params.copy()

    def set_params(self, **params) -> XGBoostFactorModel:
        self.params.update(params)
        return self


class RidgeFactorModel(FactorModel):
    def __init__(self, alpha: float = 1.0, random_state: int = 42):
        self.params = {"alpha": alpha, "random_state": random_state}
        self.model: Ridge | None = None
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> RidgeFactorModel:
        self.feature_names = list(X.columns)
        self.model = Ridge(alpha=self.params["alpha"])
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)

    def get_feature_importance(self) -> dict[str, float]:
        if self.model is None:
            return {}
        coef = np.abs(self.model.coef_)
        return dict(zip(self.feature_names, coef, strict=False))

    def get_params(self) -> dict:
        return self.params.copy()

    def set_params(self, **params) -> RidgeFactorModel:
        self.params.update(params)
        return self


def create_model(model_type: str, **params) -> FactorModel:
    model_type = model_type.lower()
    if model_type in ("lightgbm", "lgb"):
        return LightGBMFactorModel(**params)
    if model_type in ("xgboost", "xgb"):
        return XGBoostFactorModel(**params)
    if model_type in ("ridge", "linear"):
        return RidgeFactorModel(**params)
    raise ValueError(
        f"Unknown model type: {model_type}. Available: lightgbm, xgboost, ridge"
    )


def train_factor_model(
    model: FactorModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
    early_stopping_rounds: int = 50,
) -> ModelResult:
    eval_set = [(X_val, y_val)] if X_val is not None and y_val is not None else None

    model.fit(
        X_train, y_train, eval_set=eval_set, early_stopping_rounds=early_stopping_rounds
    )

    train_pred = model.predict(X_train)
    train_score = float(np.sqrt(mean_squared_error(y_train, train_pred)))

    val_score = 0.0
    if X_val is not None and y_val is not None:
        val_pred = model.predict(X_val)
        val_score = float(np.sqrt(mean_squared_error(y_val, val_pred)))

    test_score = None
    if X_test is not None and y_test is not None:
        test_pred = model.predict(X_test)
        test_score = float(np.sqrt(mean_squared_error(y_test, test_pred)))

    importance = model.get_feature_importance()
    predictions = pd.Series(train_pred, index=X_train.index, name="prediction")

    return ModelResult(
        model_name=model.__class__.__name__,
        train_score=train_score,
        val_score=val_score,
        test_score=test_score,
        feature_importance=importance,
        predictions=predictions,
        model=model,
    )


def purged_kfold_cv(
    model: FactorModel,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    purge_gap: int = 5,
    param_grid: dict | None = None,
) -> CVResult:
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=purge_gap)
    fold_scores = []
    all_importance = []

    best_params = model.get_params()
    best_score = float("inf")

    if param_grid:
        pass

    for train_idx, test_idx in tscv.split(X):
        purge_end = max(0, test_idx[0] - purge_gap)
        purged_train_idx = train_idx[train_idx < purge_end]

        if len(purged_train_idx) < 10:
            continue

        X_fold_train = X.iloc[purged_train_idx]
        y_fold_train = y.iloc[purged_train_idx]
        X_fold_test = X.iloc[test_idx]
        y_fold_test = y.iloc[test_idx]

        fold_model = create_model(
            model.__class__.__name__.replace("FactorModel", "").lower(),
            **model.get_params(),
        )
        fold_model.fit(X_fold_train, y_fold_train)

        pred = fold_model.predict(X_fold_test)
        score = float(np.sqrt(mean_squared_error(y_fold_test, pred)))
        fold_scores.append(score)

        imp = fold_model.get_feature_importance()
        all_importance.append(imp)

        if score < best_score:
            best_score = score
            best_params = fold_model.get_params()

    agg_importance = {}
    if all_importance:
        all_keys = set().union(*[set(d.keys()) for d in all_importance])
        for k in all_keys:
            vals = [d.get(k, 0) for d in all_importance]
            agg_importance[k] = float(np.mean(vals))

    return CVResult(
        model_name=model.__class__.__name__,
        fold_scores=fold_scores,
        mean_score=float(np.mean(fold_scores)) if fold_scores else 0.0,
        std_score=float(np.std(fold_scores)) if fold_scores else 0.0,
        best_params=best_params,
        feature_importance=agg_importance,
    )


def compute_shap_values(
    model: FactorModel,
    X: pd.DataFrame,
    max_samples: int = 1000,
) -> dict | None:
    if not SHAP_AVAILABLE:
        return None

    if not hasattr(model, "model") or model.model is None:
        return None

    try:
        X_sample = X.sample(n=min(max_samples, len(X)), random_state=42)

        if isinstance(model, (LightGBMFactorModel, XGBoostFactorModel)):
            explainer = shap.TreeExplainer(model.model)
        else:
            explainer = shap.Explainer(model.model, X_sample)

        shap_values = explainer.shap_values(X_sample)

        return {
            "shap_values": shap_values,
            "expected_value": explainer.expected_value,
            "feature_names": list(X.columns),
            "sample_indices": X_sample.index.tolist(),
        }
    except Exception as e:
        return {"error": str(e)}


def get_shap_feature_importance(shap_result: dict) -> dict[str, float]:
    if not shap_result or "shap_values" not in shap_result:
        return {}

    shap_vals = shap_result["shap_values"]
    feature_names = shap_result["feature_names"]

    if hasattr(shap_vals, "shape") and len(shap_vals.shape) == 2:
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    else:
        mean_abs_shap = (
            np.abs(shap_vals).mean(axis=0) if hasattr(shap_vals, "mean") else []
        )

    return dict(zip(feature_names, mean_abs_shap.tolist(), strict=False))


def ensemble_predictions(
    models: list[FactorModel],
    X: pd.DataFrame,
    weights: list[float] | None = None,
) -> np.ndarray:
    if not models:
        return np.array([])

    predictions = []
    for model in models:
        pred = model.predict(X)
        predictions.append(pred)

    pred_array = np.column_stack(predictions)

    if weights:
        weights = np.array(weights) / np.sum(weights)
        return np.average(pred_array, axis=1, weights=weights)
    return np.mean(pred_array, axis=1)
