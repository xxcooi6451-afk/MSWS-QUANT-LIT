# quant/execution/__init__.py
"""
Execution module for trading system.
"""

from .fee_model import (
    ASSET_FEE_PRESETS,
    FeeSchedule,
    estimate_commission,
    schedule_for,
)
from .protocols import (
    AccountInfo,
    BrokerAdapter,
    ExecutionReport,
    ExecutionTiming,
    OrderRequest,
    OrderResponse,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    TimeInForce,
    next_open_timing,
)
from .tca import (
    TCAResult,
    aggregate_tca,
    analyze_algorithm_result,
    analyze_execution,
    benchmark_prices,
    write_tca_report,
)

__all__ = [
    "OrderSide",
    "OrderType",
    "OrderStatus",
    "TimeInForce",
    "OrderRequest",
    "OrderResponse",
    "ExecutionReport",
    "Position",
    "AccountInfo",
    "BrokerAdapter",
    "ExecutionTiming",
    "next_open_timing",
    "TCAResult",
    "aggregate_tca",
    "analyze_algorithm_result",
    "analyze_execution",
    "benchmark_prices",
    "write_tca_report",
    "FeeSchedule",
    "ASSET_FEE_PRESETS",
    "schedule_for",
    "estimate_commission",
]
