"""Factor evaluation: IC, ICIR, quantile returns, and turnover.

Exports load **lazily** (PEP 562).  This package re-exported every submodule
eagerly, which dragged in scikit-learn, scipy and the backtest tree on any
import - including inside every Windows ``spawn`` worker.  ``from
quant.factors_zoo.evaluation import compute_ic`` and
``quant.factors_zoo.evaluation.compute_ic`` both still work; the owning
submodule is imported on first use.
"""
from __future__ import annotations

import importlib
from typing import Any

# public name -> submodule that defines it
_EXPORTS: dict[str, str] = {
    # autocorrelation
    "AutocorrelationResult": "autocorrelation",
    "compute_factor_autocorrelation": "autocorrelation",
    "compute_rank_autocorrelation": "autocorrelation",
    "compute_turnover_analysis": "autocorrelation",
    # decay
    "DecayAnalysis": "decay",
    "analyze_decay": "decay",
    # ic
    "FactorEvaluation": "ic",
    "ICAnalysis": "ic",
    "ICPeriodResult": "ic",
    "compute_confidence_interval": "ic",
    "compute_ic": "ic",
    "compute_ic_analysis": "ic",
    "compute_ic_series": "ic",
    "compute_information_ratio_annualized": "ic",
    "compute_rolling_ic": "ic",
    "evaluate_factor": "ic",
    "evaluate_factor_comprehensive": "ic",
    "evaluate_factor_series": "ic",
    "evaluate_ic_significance": "ic",
    # ml_models
    "LIGHTGBM_AVAILABLE": "ml_models",
    "SHAP_AVAILABLE": "ml_models",
    "XGBOOST_AVAILABLE": "ml_models",
    "CVResult": "ml_models",
    "FactorModel": "ml_models",
    "LightGBMFactorModel": "ml_models",
    "ModelResult": "ml_models",
    "RidgeFactorModel": "ml_models",
    "XGBoostFactorModel": "ml_models",
    "compute_shap_values": "ml_models",
    "create_model": "ml_models",
    "ensemble_predictions": "ml_models",
    "get_shap_feature_importance": "ml_models",
    "purged_kfold_cv": "ml_models",
    "train_factor_model": "ml_models",
    # optimization
    "OPTUNA_AVAILABLE": "optimization",
    "OptimizationResult": "optimization",
    "WeightOptimizationResult": "optimization",
    "get_optuna_importance": "optimization",
    "optimize_factor_weights": "optimization",
    "optimize_hyperparameters": "optimization",
    "optimize_model_hyperparams": "optimization",
    "plot_optimization_history": "optimization",
    # parallel
    "ParallelFactorEvaluator": "parallel",
    "get_n_jobs": "parallel",
    "parallel_backtest": "parallel",
    "parallel_factor_evaluation": "parallel",
    "parallel_factor_mining": "parallel",
    "parallel_map": "parallel",
    "parallel_optimization": "parallel",
    "parallelize": "parallel",
    # preprocess
    "neutralize": "preprocess",
    "preprocess_factor": "preprocess",
    "standardize": "preprocess",
    "winsorize": "preprocess",
    # quantile
    "factor_quantile_returns": "quantile",
    "is_monotonic": "quantile",
    # risk_metrics
    "MonteCarloResult": "risk_metrics",
    "StressTestResult": "risk_metrics",
    "VaRResult": "risk_metrics",
    "compute_factor_var": "risk_metrics",
    "compute_historical_var": "risk_metrics",
    "compute_max_drawdown": "risk_metrics",
    "compute_monte_carlo_var": "risk_metrics",
    "compute_parametric_var": "risk_metrics",
    "compute_portfolio_var": "risk_metrics",
    "run_stress_test": "risk_metrics",
    # turnover
    "factor_turnover": "turnover",
}

__all__ = [
    "FactorEvaluation",
    "ICAnalysis",
    "ICPeriodResult",
    "compute_confidence_interval",
    "compute_ic_analysis",
    "compute_ic_series",
    "compute_information_ratio_annualized",
    "compute_rolling_ic",
    "evaluate_ic_significance",
    "evaluate_factor_comprehensive",
    "DecayAnalysis",
    "analyze_decay",
    "neutralize",
    "preprocess_factor",
    "standardize",
    "winsorize",
    "compute_ic",
    "evaluate_factor",
    "evaluate_factor_series",
    "factor_quantile_returns",
    "is_monotonic",
    "factor_turnover",
    "AutocorrelationResult",
    "compute_factor_autocorrelation",
    "compute_rank_autocorrelation",
    "compute_turnover_analysis",
    "FactorModel",
    "LightGBMFactorModel",
    "XGBoostFactorModel",
    "RidgeFactorModel",
    "ModelResult",
    "CVResult",
    "create_model",
    "train_factor_model",
    "purged_kfold_cv",
    "compute_shap_values",
    "get_shap_feature_importance",
    "ensemble_predictions",
    "LIGHTGBM_AVAILABLE",
    "XGBOOST_AVAILABLE",
    "SHAP_AVAILABLE",
    "OptimizationResult",
    "WeightOptimizationResult",
    "optimize_hyperparameters",
    "optimize_factor_weights",
    "optimize_model_hyperparams",
    "get_optuna_importance",
    "plot_optimization_history",
    "OPTUNA_AVAILABLE",
    "VaRResult",
    "StressTestResult",
    "MonteCarloResult",
    "compute_historical_var",
    "compute_parametric_var",
    "compute_monte_carlo_var",
    "run_stress_test",
    "compute_max_drawdown",
    "compute_factor_var",
    "compute_portfolio_var",
    "get_n_jobs",
    "parallel_map",
    "parallel_factor_evaluation",
    "parallel_factor_mining",
    "parallel_backtest",
    "parallel_optimization",
    "parallelize",
    "ParallelFactorEvaluator",
]


def __getattr__(name: str) -> Any:
    """Import the owning submodule on first access of an exported name."""
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    submodule = _EXPORTS.get(name)
    if submodule is not None:
        value = getattr(importlib.import_module(f".{submodule}", __name__), name)
        globals()[name] = value
        return value

    # Fall back to treating the name as a submodule, so
    # ``from ...evaluation import ic`` keeps working.
    try:
        module = importlib.import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        if getattr(exc, "name", None) != f"{__name__}.{name}":
            raise
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(__all__))
