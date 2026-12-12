"""CommissionBao Broker Adapter (佣金宝).

HTTP API based broker for Chinese A-shares.
Documentation: https://www.commissionbao.cn/
"""
from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any

from quant.services.broker_http import new_session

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


class CommissionBaoError(RuntimeError):
    """CommissionBao API returned a business error."""


class CommissionBaoBroker(BrokerAdapter):
    """CommissionBao (佣金宝) broker adapter."""

    name = "commission_bao"
    environment = "live"
    order_routing = "disabled"
    fill_mode = "unavailable"
    supports_margin = True
    supports_short = True

    BASE_URL = "https://api.commissionbao.cn/v1"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.app_key = self.config.get("app_key")
        self.app_secret = self.config.get("app_secret")
        self.account_id = self.config.get("account_id")
        self.session = new_session()
        self._connected = False

    def connect(self) -> bool:
        if not self.app_key or not self.app_secret:
            raise ValueError("CommissionBao requires app_key and app_secret")

        # Test connection
        try:
            self._request("GET", "/account/info")
            self._connected = True
        except Exception as e:
            print(f"CommissionBao connection failed: {e}")
            return False
        else:
            return True

    def disconnect(self) -> None:
        self.session.close()
        self._connected = False

    def _sign(self, params: dict) -> str:
        """Generate HMAC signature."""
        sorted_params = sorted(params.items())
        query_string = "&".join(f"{k}={v}" for k, v in sorted_params)
        return hmac.new(
            self.app_secret.encode(),
            query_string.encode(),
            hashlib.sha256
        ).hexdigest()

    def _request(self, method: str, endpoint: str, params: dict | None = None, data: dict | None = None) -> dict:
        url = f"{self.BASE_URL}{endpoint}"
        params = params or {}
        params["app_key"] = self.app_key
        params["timestamp"] = int(time.time() * 1000)
        params["sign"] = self._sign(params)

        response = self.session.request(method, url, params=params, json=data, timeout=10)
        response.raise_for_status()
        result = response.json()
        if result.get("code") != 0:
            raise CommissionBaoError(f"API error: {result.get('msg', 'Unknown error')}")
        return result.get("data", {})

    def get_account(self) -> AccountInfo:
        data = self._request("GET", "/account/info", {"account_id": self.account_id})
        return AccountInfo(
            account_id=data.get("account_id", self.account_id),
            total_value=float(data.get("total_asset", 0)),
            cash=float(data.get("available_cash", 0)),
            buying_power=float(data.get("buying_power", 0)),
            margin_used=float(data.get("margin_used", 0)),
            margin_available=float(data.get("margin_available", 0)),
            day_pnl=float(data.get("day_pnl", 0)),
            total_pnl=float(data.get("total_pnl", 0)),
        )

    def get_positions(self) -> list:
        data = self._request("GET", "/position/list", {"account_id": self.account_id})
        return [
            Position(
                symbol=item["symbol"],
                quantity=float(item["quantity"]),
                avg_cost=float(item["avg_price"]),
                market_value=float(item["market_value"]),
                unrealized_pnl=float(item.get("unrealized_pnl", 0)),
                realized_pnl=float(item.get("realized_pnl", 0)),
            )
            for item in data.get("positions", [])
        ]

    def place_order(self, order: Order) -> ExecutionReport:
        if not self.live_ready or self.order_routing != "live":
            order.status = OrderStatus.REJECTED
            return self._report(
                order,
                status=order.status,
                message="Live order routing is not implemented or approved",
            )
        if not self._connected:
            return self._report(order, status=OrderStatus.REJECTED, message="Not connected")

        side_map = {OrderSide.BUY: "BUY", OrderSide.SELL: "SELL"}
        type_map = {
            OrderType.MARKET: "MARKET",
            OrderType.LIMIT: "LIMIT",
        }

        params = {
            "account_id": self.account_id,
            "symbol": order.symbol,
            "side": side_map[order.side],
            "order_type": type_map.get(order.order_type, "LIMIT"),
            "quantity": int(order.quantity),
        }
        if order.order_type == OrderType.LIMIT:
            params["price"] = order.price

        try:
            data = self._request("POST", "/order/place", params=params)
            order.broker_order_id = data.get("order_id")
            order.status = OrderStatus.SUBMITTED
        except Exception as e:
            return self._report(order, status=OrderStatus.REJECTED, message=str(e))
        else:
            return self._report(
                order, status=OrderStatus.SUBMITTED, message="Order submitted"
            )

    def cancel_order(self, order_id: str) -> bool:
        try:
            self._request("POST", "/order/cancel", {"order_id": order_id})
        except Exception:
            return False
        else:
            return True

    def get_order(self, order_id: str) -> Order | None:
        try:
            self._request("GET", "/order/detail", {"order_id": order_id})
            # Convert to Order object
        except Exception:
            return None
        else:
            return None  # Simplified

    def get_open_orders(self) -> list:
        try:
            self._request("GET", "/order/open", {"account_id": self.account_id})
        except Exception:
            return []
        else:
            return []  # Simplified

    def get_trading_hours(self) -> list[tuple[str, str]]:
        return [("09:30", "11:30"), ("13:00", "15:00")]
