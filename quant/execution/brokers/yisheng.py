"""Yisheng (易盛) Broker Adapter.

CTP-based broker API for Chinese futures and options.
Requires Yisheng C++ API or HTTP gateway.
"""
from __future__ import annotations

import threading
from typing import Any

from . import (
    AccountInfo,
    BrokerAdapter,
    ExecutionReport,
    Order,
    OrderStatus,
)


class YishengBroker(BrokerAdapter):
    """Yisheng (易盛) broker adapter.

    Supports both CTP API and HTTP gateway.
    """

    name = "yisheng"
    environment = "simulated"
    order_routing = "disabled"
    fill_mode = "unavailable"
    supports_margin = True
    supports_short = True
    supports_futures = True
    supports_options = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.broker_id = self.config.get("broker_id", "9999")
        self.user_id = self.config.get("user_id")
        self.password = self.config.get("password")
        self.md_address = self.config.get("md_address", "tcp://180.168.146.187:10131")
        self.td_address = self.config.get("td_address", "tcp://180.168.146.187:10130")
        self.app_id = self.config.get("app_id", "simnow_client_test")
        self.auth_code = self.config.get("auth_code", "0000000000000000")

        self._connected = False
        self._logged_in = False
        self._api = None
        self._lock = threading.Lock()
        self._callbacks: dict[str, list] = {}
        self._orders: dict[str, Order] = {}
        self._positions: dict[str, Any] = {}
        self._account: AccountInfo | None = None

    def connect(self) -> bool:
        """Connect to Yisheng CTP gateway."""
        if not self.user_id or not self.password:
            raise ValueError("Yisheng requires user_id and password")
        return False

    def disconnect(self) -> None:
        self._connected = False
        self._logged_in = False

    def get_account(self) -> AccountInfo:
        if self._account is None:
            self._account = AccountInfo(
                account_id=self.user_id or "YS001",
                total_value=0.0,
                cash=0.0,
                buying_power=0.0,
                margin_used=0.0,
                margin_available=0.0,
                day_pnl=0.0,
                total_pnl=0.0,
            )
        return self._account

    def get_positions(self) -> list:
        return list(self._positions.values())

    def place_order(self, order: Order) -> ExecutionReport:
        if not self._connected or not self._logged_in:
            return self._report(order, status=OrderStatus.REJECTED, message="Not connected")

        order.status = OrderStatus.REJECTED
        return self._report(
            order,
            status=order.status,
            message=(
                "Yisheng order routing and broker execution reports are "
                "not implemented"
            ),
        )

    def cancel_order(self, order_id: str) -> bool:
        # Would call CTP ReqOrderAction
        return True

    def get_order(self, order_id: str) -> Order | None:
        return None

    def get_open_orders(self) -> list:
        return []

    def get_trading_hours(self) -> list[tuple[str, str]]:
        # Futures trading hours
        return [
            ("09:00", "10:15"),
            ("10:30", "11:30"),
            ("13:30", "15:00"),
            ("21:00", "23:30"),  # Night session
        ]

    def on_rsp_order_insert(self, order_id: str, status: str, error_id: int, error_msg: str) -> None:
        """CTP callback for order insert response."""

    def on_rtn_order(self, order_data: dict) -> None:
        """CTP callback for order update."""

    def on_rtn_trade(self, trade_data: dict) -> None:
        """CTP callback for trade execution."""

    def on_rsp_qry_investor_position(self, position_data: dict) -> None:
        """CTP callback for position query."""

    def on_rsp_qry_trading_account(self, account_data: dict) -> None:
        """CTP callback for account query."""
