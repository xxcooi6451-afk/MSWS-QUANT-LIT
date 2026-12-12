"""Mock Broker for Testing.

Simulates a broker for backtesting and development.
"""

from __future__ import annotations

import random
import uuid
from datetime import datetime
from math import isfinite
from typing import Any

from . import (
    AccountInfo,
    BrokerAdapter,
    ExecutionReport,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)


class MockBroker(BrokerAdapter):
    """Mock broker for testing and development."""

    name = "mock"
    environment = "paper"
    order_routing = "simulated"
    fill_mode = "simulated"
    supports_margin = True
    supports_short = True
    supports_options = True
    supports_futures = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.account = AccountInfo(
            account_id="MOCK001",
            total_value=1_000_000.0,
            cash=1_000_000.0,
            buying_power=1_000_000.0,
            margin_used=0.0,
            margin_available=1_000_000.0,
            day_pnl=0.0,
            total_pnl=0.0,
        )
        self.positions: dict[str, Any] = {}
        self.orders: dict[str, Order] = {}
        self.order_counter = 0
        self.market_prices: dict[str, float] = {}
        self.slippage_bps = self.config.get("slippage_bps", 5)
        self.commission_rate = self.config.get("commission_rate", 0.0003)
        self.min_commission = self.config.get("min_commission", 5.0)
        self._latency_ms = self.config.get("latency_ms", 10)
        self._fill_probability = self.config.get("fill_probability", 1.0)
        self._reject_probability = self.config.get("reject_probability", 0.0)

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def set_market_price(self, symbol: str, price: float) -> None:
        """Set mock market price for a symbol."""
        if not isfinite(price) or price <= 0:
            raise ValueError("Mock market price must be finite and positive")
        self.market_prices[symbol] = price

    def get_market_price(self, symbol: str) -> float:
        """Get current market price (mock)."""
        if symbol in self.market_prices:
            return self.market_prices[symbol]
        raise ValueError(f"No explicit simulated market price for {symbol}")

    def get_account(self) -> AccountInfo:
        # Update total value based on positions
        total_mv = sum(p.market_value for p in self.account.positions.values())
        self.account.total_value = self.account.cash + total_mv
        self.account.buying_power = self.account.cash
        if self.account.margin_available > 0:
            self.account.buying_power += self.account.margin_available
        self.account.updated_at = datetime.now()
        return self.account

    def get_positions(self) -> list:
        return list(self.account.positions.values())

    def _generate_order_id(self) -> str:
        self.order_counter += 1
        return f"MOCK{self.order_counter:08d}"

    def place_order(self, order: Order) -> ExecutionReport:
        if not self._connected:
            return self._report(
                order, status=OrderStatus.REJECTED, message="Not connected"
            )

        # Check reject probability
        if random.random() < self._reject_probability:
            order.status = OrderStatus.REJECTED
            return self._report(
                order, status=OrderStatus.REJECTED, message="Random rejection"
            )

        # Validate order
        if order.quantity < self.min_order_size:
            order.status = OrderStatus.REJECTED
            return self._report(
                order,
                status=OrderStatus.REJECTED,
                message=f"Quantity below minimum {self.min_order_size}",
            )

        if order.order_type == OrderType.LIMIT and order.price is None:
            order.status = OrderStatus.REJECTED
            return self._report(
                order, status=OrderStatus.REJECTED, message="Limit price required"
            )

        order.broker_order_id = self._generate_order_id()
        order.status = OrderStatus.SUBMITTED
        order.created_at = datetime.now()
        self.orders[order.broker_order_id] = order

        try:
            # Try to fill immediately (mock).
            if random.random() < self._fill_probability:
                self._fill_order(order)
        except ValueError as exc:
            order.status = OrderStatus.REJECTED
            return self._report(order, status=order.status, message=str(exc))

        self._emit_order_update(order)
        return self._report(order, status=order.status, message="Order submitted")

    def _fill_order(self, order: Order) -> None:
        market_price = self.get_market_price(order.symbol)

        if order.order_type == OrderType.MARKET:
            fill_price = market_price
        elif order.order_type == OrderType.LIMIT:
            if (
                order.side == OrderSide.BUY
                and order.price >= market_price
                or order.side == OrderSide.SELL
                and order.price <= market_price
            ):
                fill_price = market_price
            else:
                return  # Not filled
        else:
            return

        # Apply slippage
        slippage = market_price * self.slippage_bps / 10000
        if order.side == OrderSide.BUY:
            fill_price += slippage
        else:
            fill_price -= slippage

        # Calculate commission
        notional = fill_price * order.quantity
        commission = max(notional * self.commission_rate, self.min_commission)

        # Create fill
        fill = {
            "fill_id": str(uuid.uuid4()),
            "symbol": order.symbol,
            "side": order.side.value,
            "quantity": order.quantity,
            "price": round(fill_price, 2),
            "commission": round(commission, 2),
            "timestamp": datetime.now(),
        }

        order.fills.append(fill)
        order.filled_qty = order.quantity
        order.avg_fill_price = fill_price
        order.commission = commission
        order.status = OrderStatus.FILLED
        order.updated_at = datetime.now()

        self._update_account_for_fill(order, fill_price, market_price, commission)

        self._emit_trade(
            {
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": order.quantity,
                "price": fill_price,
                "commission": commission,
                "timestamp": datetime.now(),
            }
        )

    def _update_account_for_fill(
        self,
        order: Order,
        fill_price: float,
        market_price: float,
        commission: float,
    ) -> None:
        cost = fill_price * order.quantity + commission
        if order.side == OrderSide.BUY:
            self.account.cash -= cost
            if order.symbol in self.account.positions:
                pos = self.account.positions[order.symbol]
                new_qty = pos.quantity + order.quantity
                pos.avg_cost = (
                    pos.avg_cost * pos.quantity + fill_price * order.quantity
                ) / new_qty
                pos.quantity = new_qty
                pos.market_value = new_qty * market_price
            else:
                self.account.positions[order.symbol] = Position(
                    symbol=order.symbol,
                    quantity=order.quantity,
                    avg_cost=fill_price,
                    market_value=order.quantity * market_price,
                    unrealized_pnl=0.0,
                    realized_pnl=0.0,
                )
        else:
            self.account.cash += fill_price * order.quantity - commission
            if order.symbol in self.account.positions:
                pos = self.account.positions[order.symbol]
                pos.quantity -= order.quantity
                realized = (fill_price - pos.avg_cost) * order.quantity - commission
                pos.realized_pnl += realized
                if pos.quantity <= 0:
                    del self.account.positions[order.symbol]
                else:
                    pos.market_value = pos.quantity * market_price
            else:
                # Short selling
                self.account.positions[order.symbol] = Position(
                    symbol=order.symbol,
                    quantity=-order.quantity,
                    avg_cost=fill_price,
                    market_value=-order.quantity * market_price,
                    unrealized_pnl=0.0,
                    realized_pnl=0.0,
                )

    def cancel_order(self, order_id: str) -> bool:
        if order_id not in self.orders:
            return False
        order = self.orders[order_id]
        if not order.is_active:
            return False
        order.status = OrderStatus.CANCELLED
        order.updated_at = datetime.now()
        self._emit_order_update(order)
        return True

    def get_order(self, order_id: str) -> Order | None:
        return self.orders.get(order_id)

    def get_open_orders(self) -> list[Order]:
        return [o for o in self.orders.values() if o.is_active]

    def get_trading_hours(self) -> list[tuple[str, str]]:
        return [("09:30", "11:30"), ("13:00", "15:00")]
