"""Pluggable ML model layer.

Every model implements :class:`BaseModel` (``fit``/``predict``). A registry maps
short names to constructors so strategies stay model-agnostic. scikit-learn and
torch models are available out of the box; LightGBM / XGBoost register
themselves only when installed.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np

try:  # optional dependency
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    SKLEARN = True
except Exception:  # pragma: no cover
    SKLEARN = False

try:  # optional dependency
    import torch
    import torch.nn as nn
    TORCH = True
except Exception:  # pragma: no cover
    TORCH = False


class BaseModel(ABC):
    """Abstract model interface: fit on ``(X, y)`` then ``predict`` scores."""

    name: str = "base"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> BaseModel:
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    def fit_predict(self, X: np.ndarray, y: np.ndarray, X_pred: np.ndarray) -> np.ndarray:
        self.fit(X, y)
        return self.predict(X_pred)


class RidgeModel(BaseModel):
    """Linear ridge regression (baseline)."""

    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        if not SKLEARN:
            raise ImportError("scikit-learn required for RidgeModel")
        self.alpha = alpha
        self._scaler = StandardScaler()
        self._model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> RidgeModel:
        del kwargs
        Xs = self._scaler.fit_transform(X)
        self._model.fit(Xs, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(self._scaler.transform(X))


class LogisticModel(BaseModel):
    """Logistic regression for direction classification."""

    name = "logistic"

    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        if not SKLEARN:
            raise ImportError("scikit-learn required for LogisticModel")
        self._scaler = StandardScaler()
        self._model = LogisticRegression(C=C, max_iter=max_iter)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> LogisticModel:
        del kwargs
        Xs = self._scaler.fit_transform(X)
        self._model.fit(Xs, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Score = probability of the positive class.
        proba = self._model.predict_proba(self._scaler.transform(X))
        return proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]


class GBMModel(BaseModel):
    """Gradient boosting regressor (LightGBM-style, sklearn fallback)."""

    name = "gbm"

    def __init__(self, n_estimators: int = 200, max_depth: int = 3,
                 learning_rate: float = 0.05, subsample: float = 0.8,
                 random_state: int = 42):
        if not SKLEARN:
            raise ImportError("scikit-learn required for GBMModel")
        self._model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=random_state,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> GBMModel:
        del kwargs
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


class RandomForestModel(BaseModel):
    """Random forest regressor."""

    name = "random_forest"

    def __init__(self, n_estimators: int = 200, max_depth: int | None = None,
                 random_state: int = 42):
        if not SKLEARN:
            raise ImportError("scikit-learn required for RandomForestModel")
        self._model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> RandomForestModel:
        del kwargs
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


if TORCH:  # pragma: no cover - heavy training path
    class _MLP(nn.Module):
        def __init__(self, n_in: int, hidden: tuple[int, ...] = (64, 32), dropout: float = 0.1):
            super().__init__()
            layers: list[nn.Module] = []
            prev = n_in
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):  # noqa: D102
            return self.net(x).squeeze(-1)


class MLPModel(BaseModel):
    """Small feed-forward network (torch) for non-linear factor blending."""

    name = "mlp"

    def __init__(self, hidden: tuple[int, ...] = (64, 32), epochs: int = 60,
                 lr: float = 1e-3, batch_size: int = 256, dropout: float = 0.1,
                 random_state: int = 42):
        if not TORCH:
            raise ImportError("torch required for MLPModel")
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.dropout = dropout
        self.random_state = random_state
        self._scaler = StandardScaler() if SKLEARN else None
        self._net = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> MLPModel:
        del kwargs
        torch.manual_seed(self.random_state)
        Xs = self._scaler.fit_transform(X) if self._scaler else X
        ymean, ystd = float(np.mean(y)), float(np.std(y) + 1e-8)
        yt = torch.tensor((y - ymean) / ystd, dtype=torch.float32)
        Xt = torch.tensor(Xs, dtype=torch.float32)

        self._net = _MLP(Xs.shape[1], self.hidden, self.dropout)
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        n = Xt.shape[0]
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            self._net.train()
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                out = self._net(Xt[idx])
                loss = loss_fn(out, yt[idx])
                loss.backward()
                opt.step()
        self._ymean, self._ystd = ymean, ystd
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scaler.transform(X) if self._scaler else X
        self._net.eval()
        with torch.no_grad():
            out = self._net(torch.tensor(Xs, dtype=torch.float32)).numpy()
        return out * self._ystd + self._ymean


class LightGBMModel(BaseModel):
    """LightGBM regressor (registered only when lightgbm is installed)."""

    name = "lightgbm"

    def __init__(self, **params: Any):
        try:
            import lightgbm as lgb  # noqa: F401
        except Exception as exc:  # pragma: no cover
            raise ImportError("lightgbm is not installed") from exc
        import lightgbm as lgb

        from quant.ml.lgbm_ashare import merge_ashare_defaults
        defaults = merge_ashare_defaults()
        defaults.update(params)
        self._model = lgb.LGBMRegressor(**defaults)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> LightGBMModel:
        del kwargs
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


class XGBoostModel(BaseModel):
    """XGBoost regressor (registered only when xgboost is installed)."""

    name = "xgboost"

    def __init__(self, **params: Any):
        try:
            import xgboost as xgb  # noqa: F401
        except Exception as exc:  # pragma: no cover
            raise ImportError("xgboost is not installed") from exc
        import xgboost as xgb
        defaults = {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
                        "subsample": 0.8, "random_state": 42}
        defaults.update(params)
        self._model = xgb.XGBRegressor(**defaults)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> XGBoostModel:
        del kwargs
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, Callable[..., BaseModel]] = {}


def register_model(name: str, factory: Callable[..., BaseModel]) -> None:
    MODEL_REGISTRY[name] = factory


def create_model(name: str, **params: Any) -> BaseModel:
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"unknown model {name!r}; available: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name](**params)


def available_models() -> list[str]:
    return sorted(MODEL_REGISTRY)


def _register_defaults() -> None:
    if SKLEARN:
        register_model("ridge", RidgeModel)
        register_model("logistic", LogisticModel)
        register_model("gbm", GBMModel)
        register_model("random_forest", RandomForestModel)
    if TORCH and SKLEARN:
        register_model("mlp", MLPModel)
    # Optional gradient-boosting libraries.
    try:
        import lightgbm  # noqa: F401
        register_model("lightgbm", LightGBMModel)
    except Exception:  # pragma: no cover
        pass
    try:
        import xgboost  # noqa: F401
        register_model("xgboost", XGBoostModel)
    except Exception:  # pragma: no cover
        pass


_register_defaults()

__all__ = [
    "BaseModel",
    "RidgeModel",
    "LogisticModel",
    "GBMModel",
    "RandomForestModel",
    "MLPModel",
    "LightGBMModel",
    "XGBoostModel",
    "MODEL_REGISTRY",
    "register_model",
    "create_model",
    "available_models",
]
