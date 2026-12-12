"""Broker Adapters.

Unified interface for broker integration:
  - CommissionBao (佣金宝)
  - Yisheng (易盛)
  - CTP (期货)
  - Simnow (模拟盘)
  - IBKR (Interactive Brokers)
  - XTP (迅投)
  - Mock (测试用)
"""
from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(StrEnum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(StrEnum):
    DAY = "day"
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"
    GTD = "gtd"


@dataclass
class Order:
    """Standard order representation."""
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: float | None = None
    stop_price: float | None = None
    time_in_force: TimeInForce = TimeInForce.DAY
    account_id: str | None = None
    client_order_id: str | None = None
    broker_order_id: str | None = None
    status: OrderStatus = OrderStatus.PENDING
    filled_qty: float = 0.0
    avg_fill_price: float | None = None
    commission: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)
    fills: list[dict[str, Any]] = field(default_factory=list)

    @property
    def remaining_qty(self) -> float:
        return self.quantity - self.filled_qty

    @property
    def is_active(self) -> bool:
        return self.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIAL)

    @property
    def is_complete(self) -> bool:
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.EXPIRED)


@dataclass
class Position:
    """Account position."""
    symbol: str
    quantity: float
    avg_cost: float
    market_value: float
    unrealized_pnl: float
    realized_pnl: float
    account_id: str | None = None
    currency: str = "CNY"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0


@dataclass
class AccountInfo:
    """Account summary."""
    account_id: str
    total_value: float
    cash: float
    buying_power: float
    margin_used: float
    margin_available: float
    day_pnl: float
    total_pnl: float
    positions: dict[str, Position] = field(default_factory=dict)
    currency: str = "CNY"
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionReport:
    """Order execution report."""
    order: Order
    fills: list[dict] = field(default_factory=list)
    status: OrderStatus = OrderStatus.PENDING
    message: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    environment: str = "unspecified"
    capability: dict[str, Any] = field(default_factory=dict)


class BrokerAdapter(ABC):
    """Abstract base class for broker adapters."""

    name: str = "base"
    supports_margin: bool = False
    supports_short: bool = False
    supports_options: bool = False
    supports_futures: bool = False
    min_order_size: float = 100  # A-share: 100 shares
    lot_size: float = 100
    environment: str = "live"
    live_ready: bool = False
    order_routing: str = "disabled"
    fill_mode: str = "unavailable"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self._connected = False
        self._callbacks: dict[str, list[Callable]] = {
            "on_order_update": [],
            "on_position_update": [],
            "on_account_update": [],
            "on_trade": [],
            "on_error": [],
        }

    def capability(self) -> dict[str, Any]:
        """Describe what this adapter can actually execute, not its aspiration."""
        return {
            "live_ready": bool(self.live_ready),
            "order_routing": self.order_routing,
            "fills": self.fill_mode,
        }

    def _report(
        self,
        order: Order,
        *,
        status: OrderStatus,
        message: str = "",
    ) -> ExecutionReport:
        return ExecutionReport(
            order=order,
            status=status,
            message=message,
            environment=self.environment,
            capability=self.capability(),
        )

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to broker."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close connection."""

    @abstractmethod
    def get_account(self) -> AccountInfo:
        """Get account information."""

    @abstractmethod
    def get_positions(self) -> list[Position]:
        """Get current positions."""

    @abstractmethod
    def place_order(self, order: Order) -> ExecutionReport:
        """Place a new order."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""

    @abstractmethod
    def get_order(self, order_id: str) -> Order | None:
        """Get order status."""

    @abstractmethod
    def get_open_orders(self) -> list[Order]:
        """Get all open orders."""

    def get_trading_hours(self) -> list[tuple[str, str]]:
        """Get trading hours (start, end) for each session."""
        return [("09:30", "11:30"), ("13:00", "15:00")]

    def is_market_open(self) -> bool:
        """Check if market is currently open."""
        now = datetime.now().time()
        for start, end in self.get_trading_hours():
            if start <= now.strftime("%H:%M") <= end:
                return True
        return False

    def on_order_update(self, callback: Callable[[Order], None]) -> None:
        self._callbacks["on_order_update"].append(callback)

    def on_position_update(self, callback: Callable[[Position], None]) -> None:
        self._callbacks["on_position_update"].append(callback)

    def on_account_update(self, callback: Callable[[AccountInfo], None]) -> None:
        self._callbacks["on_account_update"].append(callback)

    def on_trade(self, callback: Callable[[dict], None]) -> None:
        self._callbacks["on_trade"].append(callback)

    def on_error(self, callback: Callable[[Exception], None]) -> None:
        self._callbacks["on_error"].append(callback)

    def _emit_order_update(self, order: Order) -> None:
        for cb in self._callbacks["on_order_update"]:
            with contextlib.suppress(Exception):
                cb(order)

    def _emit_position_update(self, position: Position) -> None:
        for cb in self._callbacks["on_position_update"]:
            with contextlib.suppress(Exception):
                cb(position)

    def _emit_account_update(self, account: AccountInfo) -> None:
        for cb in self._callbacks["on_account_update"]:
            with contextlib.suppress(Exception):
                cb(account)

    def _emit_trade(self, trade: dict) -> None:
        for cb in self._callbacks["on_trade"]:
            with contextlib.suppress(Exception):
                cb(trade)

    def _emit_error(self, error: Exception) -> None:
        for cb in self._callbacks["on_error"]:
            with contextlib.suppress(Exception):
                cb(error)


class BrokerRegistry:
    """Registry for broker adapters."""

    _brokers: dict[str, type[BrokerAdapter]] = {}
    _instances: dict[str, BrokerAdapter] = {}

    @classmethod
    def register(cls, broker_class: type[BrokerAdapter]) -> None:
        cls._brokers[broker_class.name] = broker_class

    @classmethod
    def get(cls, name: str, config: dict | None = None) -> BrokerAdapter:
        if name not in cls._brokers:
            raise ValueError(f"Broker {name} not registered. Available: {list(cls._brokers.keys())}")
        if name not in cls._instances:
            cls._instances[name] = cls._brokers[name](config)
        return cls._instances[name]

    @classmethod
    def list_brokers(cls) -> list[str]:
        return list(cls._brokers.keys())

    @classmethod
    def list_capabilities(cls) -> list[dict[str, Any]]:
        capabilities = []
        for name in sorted(cls._brokers):
            broker = cls.get(name)
            capabilities.append({
                "broker": name,
                "environment": broker.environment,
                "capability": broker.capability(),
            })
        return capabilities

    @classmethod
    def create_all(cls, configs: dict[str, dict]) -> dict[str, BrokerAdapter]:
        return {name: cls.get(name, config) for name, config in configs.items()}


# Import built-in brokers
from .commission_bao import CommissionBaoBroker
from .ctp import CTPBroker
from .mock import MockBroker
from .simnow import SimnowBroker
from .yisheng import YishengBroker

# Register built-in brokers
BrokerRegistry.register(MockBroker)
BrokerRegistry.register(CommissionBaoBroker)
BrokerRegistry.register(YishengBroker)
BrokerRegistry.register(CTPBroker)
BrokerRegistry.register(SimnowBroker)
