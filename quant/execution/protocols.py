# quant/execution/protocols.py
"""
Trading system protocol definitions.
Defines core data structures and interfaces for order management,
execution reporting, and broker integration.
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Protocol


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    FAK = "FAK"
    FOK = "FOK"


class OrderStatus(Enum):
    PENDING_NEW = "PENDING_NEW"
    SUBMITTED = "SUBMITTED"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


class TimeInForce(Enum):
    DAY = "DAY"
    IOC = "IOC"
    GTC = "GTC"


@dataclass
class OrderRequest:
    """Order request data structure."""
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    strategy_id: str = ""
    account_id: str = ""
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.LIMIT
    quantity: int = 0
    price: float | None = None
    time_in_force: str = "DAY"
    algo_params: dict | None = None
    metadata: dict | None = None


@dataclass
class OrderResponse:
    """Order response from broker."""
    order_id: str
    client_order_id: str
    status: OrderStatus
    filled_qty: int = 0
    avg_price: float = 0.0
    message: str = ""
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ExecutionReport:
    """Execution report for a fill."""
    exec_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    order_id: str = ""
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    qty: int = 0
    price: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    liquidity_indicator: str | None = None


@dataclass
class Position:
    """Position data structure."""
    account_id: str
    symbol: str
    quantity: int = 0
    avg_price: float = 0.0
    market_value: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0


@dataclass
class AccountInfo:
    """Account information."""
    account_id: str
    cash: float = 0.0
    equity: float = 0.0
    buying_power: float = 0.0
    positions: list[Position] = field(default_factory=list)
    margin_used: float = 0.0
    margin_available: float = 0.0


class BrokerAdapter(Protocol):
    """Protocol for broker adapters."""

    async def connect(self) -> bool:
        """Establish connection to broker."""
        ...

    async def disconnect(self) -> bool:
        """Close connection to broker."""
        ...

    async def submit_order(self, order: OrderRequest) -> OrderResponse:
        """Submit an order to the broker."""
        ...

    async def cancel_order(self, order_id: str) -> OrderResponse:
        """Cancel an existing order."""
        ...

    async def get_order_status(self, order_id: str) -> OrderResponse:
        """Get current order status."""
        ...

    async def get_positions(self) -> list[Position]:
        """Get current positions."""
        ...

    async def get_account_info(self) -> AccountInfo:
        """Get account information."""
        ...

    async def get_executions(self, order_id: str) -> list[ExecutionReport]:
        """Get execution reports for an order."""
        ...


@dataclass(frozen=True)
class ExecutionTiming:
    """Compatibility adapter over ``quant.policies.ExecutionTiming``.

    The authoritative execution-timing enum lives in ``quant.policies``. This
    dataclass preserves the historical ``.timing`` / ``.max_wait_bars`` shape
    for execution-module callers while accepting the full timing catalog.
    """
    timing: str = "next_open"
    max_wait_bars: int = 10

    def __post_init__(self):
        from quant.exceptions import ContractViolation
        from quant.policies import ExecutionTiming as PolicyExecutionTiming

        try:
            normalized = PolicyExecutionTiming(self.timing)
        except ValueError:
            raise ContractViolation(
                f"Unsupported execution timing: {self.timing}"
            ) from None
        if self.max_wait_bars <= 0:
            raise ContractViolation("max_wait_bars must be positive")
        object.__setattr__(self, "timing", normalized.value)

    def to_policy(self):
        """Convert to the authoritative ``quant.policies.ExecutionPolicy``."""
        from quant.policies import (
            ExecutionPolicy,
        )
        from quant.policies import (
            ExecutionTiming as PolicyExecutionTiming,
        )

        return ExecutionPolicy(
            timing=PolicyExecutionTiming(self.timing),
            max_wait_bars=self.max_wait_bars,
        )


def next_open_timing(max_wait_bars: int = 10) -> ExecutionTiming:
    """Create a next-open execution timing configuration.

    Args:
        max_wait_bars: Maximum number of bars to wait for execution.

    Returns:
        ExecutionTiming instance configured for next-open execution.
    """
    return ExecutionTiming(timing="next_open", max_wait_bars=max_wait_bars)


__all__ = [
    "OrderSide", "OrderType", "OrderStatus", "TimeInForce",
    "OrderRequest", "OrderResponse", "ExecutionReport",
    "Position", "AccountInfo", "BrokerAdapter",
    "ExecutionTiming", "next_open_timing",
]
