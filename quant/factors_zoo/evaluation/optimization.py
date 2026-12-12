""""Bayesian Optimization (Optuna) + Factor Weight Optimization.

Reference: Optuna docs, Qlib optimizer, Portfolio optimization literature.
Provides hyperparameter tuning and factor combination optimization.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import minimize

if TYPE_CHECKING:
    import pandas as pd

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    optuna = None


@dataclass(frozen=True)
class OptimizationResult:
    best_params: dict
    best_value: float
    n_trials: int
    study: Any
    history: list[dict]


@dataclass(frozen=True)
class WeightOptimizationResult:
    weights: dict[str, float]
    objective_value: float
    method: str
    constraints_satisfied: bool
    factor_names: list[str]


def optimize_hyperparameters(
    objective_fn: Callable[[dict], float],
    param_space: dict,
    n_trials: int = 100,
    direction: str = "minimize",
    study_name: str | None = None,
    sampler: Any | None = None,
    pruner: Any | None = None,
    seed: int = 42,
) -> OptimizationResult:
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna not installed. Run: pip install optuna")

    if sampler is None:
        sampler = optuna.samplers.TPESampler(seed=seed)
    if pruner is None:
        pruner = optuna.pruners.MedianPruner(n_startup_trials=10)

    study = optuna.create_study(
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        study_name=study_name,
    )

    def objective(trial: optuna.Trial) -> float:
        params = {}
        for name, spec in param_space.items():
            if isinstance(spec, tuple) and len(spec) >= 2:
                if spec[0] == 'float':
                    low, high = spec[1], spec[2]
                    log = spec[3] if len(spec) > 3 else False
                    params[name] = trial.suggest_float(name, low, high, log=log)
                elif spec[0] == 'int':
                    low, high = spec[1], spec[2]
                    step = spec[3] if len(spec) > 3 else 1
                    params[name] = trial.suggest_int(name, low, high, step=step)
                elif spec[0] == 'categorical':
                    params[name] = trial.suggest_categorical(name, spec[1])
            elif isinstance(spec, list):
                params[name] = trial.suggest_categorical(name, spec)
            else:
                raise ValueError(f"Invalid param spec for {name}: {spec}")

        return objective_fn(params)

    study.optimize(objective, n_trials=n_trials)

    history = []
    for trial in study.trials:
        history.append({
            "number": trial.number,
            "value": trial.value,
            "params": trial.params,
            "state": trial.state.name,
        })

    return OptimizationResult(
        best_params=study.best_params,
        best_value=study.best_value,
        n_trials=len(study.trials),
        study=study,
        history=history,
    )


def optimize_factor_weights(
    factor_returns: pd.DataFrame,
    method: str = "max_sharpe",
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    target_return: float | None = None,
    target_risk: float | None = None,
    l1_reg: float = 0.0,
    l2_reg: float = 0.0,
) -> WeightOptimizationResult:
    n_factors = len(factor_returns.columns)
    factor_names = list(factor_returns.columns)

    returns = factor_returns.dropna()
    if len(returns) < n_factors:
        raise ValueError(f"Insufficient data: {len(returns)} rows < {n_factors} factors")

    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(min_weight, max_weight) for _ in range(n_factors)]

    def objective_max_sharpe(w):
        port_return = np.dot(w, mean_returns)
        port_var = np.dot(w, np.dot(cov_matrix, w))
        port_vol = np.sqrt(max(port_var, 1e-10))
        sharpe = (port_return - risk_free_rate) / port_vol
        reg = l1_reg * np.sum(np.abs(w)) + l2_reg * np.sum(w**2)
        return -sharpe + reg

    def objective_min_variance(w):
        port_var = np.dot(w, np.dot(cov_matrix, w))
        reg = l1_reg * np.sum(np.abs(w)) + l2_reg * np.sum(w**2)
        return port_var + reg

    def objective_risk_parity(w):
        port_var = np.dot(w, np.dot(cov_matrix, w))
        port_vol = np.sqrt(max(port_var, 1e-10))
        mrc = np.dot(cov_matrix, w) / port_vol
        rc = w * mrc
        target_rc = port_var / n_factors
        return np.sum((rc - target_rc)**2) + l2_reg * np.sum(w**2)

    def objective_target_return(w):
        port_return = np.dot(w, mean_returns)
        port_var = np.dot(w, np.dot(cov_matrix, w))
        reg = l1_reg * np.sum(np.abs(w)) + l2_reg * np.sum(w**2)
        return (port_return - target_return)**2 + port_var + reg

    def objective_target_risk(w):
        port_var = np.dot(w, np.dot(cov_matrix, w))
        reg = l1_reg * np.sum(np.abs(w)) + l2_reg * np.sum(w**2)
        return (np.sqrt(max(port_var, 1e-10)) - target_risk)**2 + reg

    if method == "max_sharpe":
        obj_fn = objective_max_sharpe
    elif method == "min_variance":
        obj_fn = objective_min_variance
    elif method == "risk_parity":
        obj_fn = objective_risk_parity
    elif method == "target_return":
        if target_return is None:
            raise ValueError("target_return required for target_return method")
        obj_fn = objective_target_return
    elif method == "target_risk":
        if target_risk is None:
            raise ValueError("target_risk required for target_risk method")
        obj_fn = objective_target_risk
    else:
        raise ValueError(f"Unknown method: {method}")

    x0 = np.ones(n_factors) / n_factors

    result = minimize(
        obj_fn, x0, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-9}
    )

    if not result.success:
        for init in [
            np.ones(n_factors) / n_factors,
            np.abs(mean_returns) / np.sum(np.abs(mean_returns)) if np.sum(np.abs(mean_returns)) > 0 else x0,
            np.random.dirichlet(np.ones(n_factors)),
        ]:
            result = minimize(obj_fn, init, method="SLSQP", bounds=bounds, constraints=constraints)
            if result.success:
                break

    weights = dict(zip(factor_names, result.x, strict=False))

    return WeightOptimizationResult(
        weights=weights,
        objective_value=result.fun,
        method=method,
        constraints_satisfied=result.success,
        factor_names=factor_names,
    )


def optimize_model_hyperparams(
    model_factory: Callable,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    param_space: dict,
    n_trials: int = 50,
    metric: str = "rmse",
) -> OptimizationResult:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    def objective(params: dict) -> float:
        model = model_factory(params)
        model.fit(X_train, y_train)
        pred = model.predict(X_val)

        if metric == "rmse":
            return float(np.sqrt(mean_squared_error(y_val, pred)))
        if metric == "mae":
            return float(mean_absolute_error(y_val, pred))
        if metric == "r2":
            return -float(r2_score(y_val, pred))
        raise ValueError(f"Unknown metric: {metric}")

    return optimize_hyperparameters(
        objective_fn=objective,
        param_space=param_space,
        n_trials=n_trials,
        direction="minimize",
    )


def get_optuna_importance(study: Any) -> dict[str, float]:
    if not OPTUNA_AVAILABLE or study is None:
        return {}
    try:
        return optuna.importance.get_param_importances(study)
    except Exception:
        return {}


def plot_optimization_history(study: Any) -> dict:
    if not OPTUNA_AVAILABLE or study is None:
        return {}

    trials = study.trials
    values = [t.value for t in trials if t.value is not None]

    if direction := getattr(study, 'direction', None):
        is_minimize = direction == optuna.study.StudyDirection.MINIMIZE
        best_so_far = []
        current_best = float('inf') if is_minimize else float('-inf')
        for v in values:
            current_best = min(current_best, v) if is_minimize else max(current_best, v)
            best_so_far.append(current_best)

    return {
        "trial_numbers": list(range(len(values))),
        "values": values,
        "best_so_far": best_so_far,
    }
