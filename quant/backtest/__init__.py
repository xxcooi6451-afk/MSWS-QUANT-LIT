"""quant/backtest — 回测核心包。"""
from .corporate_actions import (
    AdjustmentFactor,
    CorporateAction,
    PriceLimitPolicy,
    apply_forward_adjustment,
    check_price_limit,
)
from .legacy_engine import LEGACY_STATUS, legacy_metrics, run_legacy
from .performance import PerformanceEngine, PerformanceMetrics
from .reproducibility import ReproducibilityEngine, ReproducibilityResult
from .runrecord import BacktestRunContext, BacktestRunRecord, reproduce
from .strategy import StrategyEngine, generate_signals, get_strategy_engine
from .strategy_parser import StrategyParser

__all__ = [
    "BacktestRunRecord",
    "BacktestRunContext",
    "ReproducibilityEngine",
    "ReproducibilityResult",
    "reproduce",
    "PerformanceEngine",
    "PerformanceMetrics",
    "StrategyEngine",
    "generate_signals",
    "get_strategy_engine",
    "CorporateAction",
    "PriceLimitPolicy",
    "check_price_limit",
    "AdjustmentFactor",
    "apply_forward_adjustment",
    "StrategyParser",
    "LEGACY_STATUS",
    "run_legacy",
    "legacy_metrics",
]
