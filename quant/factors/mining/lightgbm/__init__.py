"""Experimental LightGBM adapters for factor-mining research.

Production model training remains in ``quant/ml/models.py::LightGBMModel``.
Importing this package does not import LightGBM or execute generated code.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "LightGBMFactorRanker": (".trainer", "LightGBMFactorRanker"),
    "FeatureEngineer": (".feature_engine", "FeatureEngineer"),
    "RollingBacktest": (".backtest", "RollingBacktest"),
    "compute_metrics": (".backtest", "compute_metrics"),
    "RiskMonitor": (".risk_monitor", "RiskMonitor"),
    "AIFactorMiner": (".ai_miner", "AIFactorMiner"),
    "FACTOR_DESCRIPTIONS": (".ai_miner", "FACTOR_DESCRIPTIONS"),
    "BenchmarkConfig": (".benchmark", "BenchmarkConfig"),
    "BenchmarkResult": (".benchmark", "BenchmarkResult"),
    "run_panel_benchmark": (".benchmark", "run_panel_benchmark"),
    "run_nested_optuna_benchmark": (".benchmark", "run_nested_optuna_benchmark"),
    "CorrelationAwareSelector": (".selector", "CorrelationAwareSelector"),
    "attribute_folds": (".importance", "attribute_folds"),
    "booster_importance": (".importance", "booster_importance"),
    "summarize_importance": (".importance", "summarize_importance"),
    "write_challenger_report": (".reporting", "write_challenger_report"),
    "evaluate_promotion_gate": (".reporting", "evaluate_promotion_gate"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve an adapter only when its public name is first accessed."""
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc

    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
