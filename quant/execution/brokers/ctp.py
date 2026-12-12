"""CTP (China Trading Platform) Broker Adapter.

Direct CTP API integration for Chinese futures.
Requires thosttraderapi.so / thostmdapi.so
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


class CTPBroker(BrokerAdapter):
    """CTP (中国期货交易平台) broker adapter.

    Direct integration with CTP C++ API via ctypes or pyctp.
    """

    name = "ctp"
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
        self.app_id = self.config.get("app_id", "simnow_client_test")
        self.auth_code = self.config.get("auth_code", "0000000000000000")
        self.md_address = self.config.get("md_address", "tcp://180.168.146.187:10131")
        self.td_address = self.config.get("td_address", "tcp://180.168.146.187:10130")

        self._trader_api = None
        self._md_api = None
        self._connected = False
        self._logged_in = False
        self._authenticated = False
        self._front_id = 0
        self._session_id = 0
        self._order_ref = 0
        self._lock = threading.Lock()
        self._orders: dict[str, Order] = {}
        self._positions: dict[str, Any] = {}
        self._account: AccountInfo | None = None
        self._callbacks_registered = False

        # Try to load CTP library
        self._load_ctp_library()

    def _load_ctp_library(self) -> None:
        """Load CTP C++ library."""
        # This would load thosttraderapi.so and thostmdapi.so
        # For pyctp users: import pyctp
        try:
            import pyctp
            self._pyctp = pyctp
            self._has_pyctp = True
        except ImportError:
            self._has_pyctp = False
            # Would load shared libraries via ctypes

    def connect(self) -> bool:
        if not self.user_id or not self.password:
            raise ValueError("CTP requires user_id and password")

        if not self._has_pyctp:
            return False

        # Real CTP connection would go here
        # This is a simplified version
        self._connected = True
        self._logged_in = True
        return True

    def disconnect(self) -> None:
        if self._trader_api:
            self._trader_api.Release()
        if self._md_api:
            self._md_api.Release()
        self._connected = False
        self._logged_in = False

    def get_account(self) -> AccountInfo:
        if self._account is None:
            self._account = AccountInfo(
                account_id=self.user_id or "CTP001",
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

    def _generate_order_ref(self) -> str:
        with self._lock:
            self._order_ref += 1
            return f"{self._order_ref:012d}"

    def place_order(self, order: Order) -> ExecutionReport:
        if not self._connected or not self._logged_in:
            return self._report(order, status=OrderStatus.REJECTED, message="Not connected")

        order.status = OrderStatus.REJECTED
        return self._report(
            order,
            status=order.status,
            message=(
                "CTP order routing and broker execution reports are not implemented"
            ),
        )

    def cancel_order(self, order_id: str) -> bool:
        # Would call ReqOrderAction
        del order_id  # 仿真路由未实现，保留接口。
        return True

    def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    def get_open_orders(self) -> list:
        return [o for o in self._orders.values() if o.is_active]


    # CTP Callbacks (would be implemented with pyctp)
    def on_front_connected(self) -> None:
        """CTP callback: trade front connected."""

    def on_front_disconnected(self, reason: int) -> None:
        """CTP callback: trade front disconnected."""

    def on_rsp_authenticate(self, error_id: int, error_msg: str) -> None:
        """CTP callback: authentication response."""
        del error_msg  # 当前仅记录成功状态。
        if error_id == 0:
            self._authenticated = True
            # Login

    def on_rsp_user_login(self, error_id: int, error_msg: str, front_id: int, session_id: int) -> None:
        """CTP callback: user login response."""
        del error_msg  # 当前仅记录成功状态。
        if error_id == 0:
            self._logged_in = True
            self._front_id = front_id
            self._session_id = session_id
            # Confirm settlement, query positions/accounts

    def on_rsp_order_insert(self, order_ref: str, error_id: int, error_msg: str) -> None:
        """CTP callback: order insert response."""

    def on_rtn_order(self, order_data: dict) -> None:
        """CTP callback: order status update."""

    def on_rtn_trade(self, trade_data: dict) -> None:
        """CTP callback: trade execution."""

    def on_rsp_qry_investor_position(self, position_data: dict, is_last: bool) -> None:
        """CTP callback: position query response."""

    def on_rsp_qry_trading_account(self, account_data: dict) -> None:
        """CTP callback: account query response."""

    def on_rsp_qry_instrument(self, instrument_data: dict, is_last: bool) -> None:
        """CTP callback: instrument query response."""

    def get_trading_hours(self) -> list[tuple[str, str]]:
        return [
            ("09:00", "10:15"),
            ("10:30", "11:30"),
            ("13:30", "15:00"),
            ("21:00", "23:30"),
        ]
