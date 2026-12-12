"""Pre-Trade Risk Control.

Real-time risk checks before order submission:
  - Position limits
  - Concentration limits
  - Leverage limits
  - Sector/industry limits
  - Turnover limits
  - Blacklist/whitelist
  - Price limit checks (涨跌停)
  - Liquidity checks
  - Self-trade prevention
"""
from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..brokers import AccountInfo, Order, OrderSide, OrderType
from ..brokers import Position as Position


class RiskCheckResult:
    """Result of a risk check."""
    def __init__(self, passed: bool, message: str = "", severity: str = "ERROR", details: dict | None = None):
        self.passed = passed
        self.message = message
        self.severity = severity  # INFO, WARNING, ERROR, CRITICAL
        self.details = details or {}
        self.timestamp = datetime.now()

    def __bool__(self) -> bool:
        return self.passed


@dataclass
class RiskLimits:
    """Risk limit configuration."""
    max_position_pct: float = 0.10          # Max single position as % of portfolio
    max_sector_pct: float = 0.30            # Max sector concentration
    max_industry_pct: float = 0.20          # Max industry concentration
    max_leverage: float = 1.0               # Max leverage (1.0 = no leverage)
    max_gross_exposure: float = 1.0         # Max gross exposure
    max_net_exposure: float = 1.0           # Max net exposure
    max_turnover_daily: float = 2.0         # Max daily turnover
    max_order_size_pct: float = 0.05        # Max order as % of ADV
    max_order_value: float = 1_000_000      # Max single order value
    min_cash_buffer: float = 0.02           # Min cash buffer %
    price_limit_buffer: float = 0.02        # Buffer from limit price (2%)
    blacklist: list[str] = field(default_factory=list)
    whitelist: list[str] = field(default_factory=list)  # If set, only these allowed
    forbidden_sectors: list[str] = field(default_factory=list)
    max_correlation: float = 0.8            # Max correlation with existing positions
    min_liquidity_adv: float = 1_000_000    # Min average daily volume
    max_holding_days: int = 365             # Max holding period
    stop_loss_pct: float | None = None      # Portfolio stop loss


class RiskCheck(ABC):
    """Abstract base class for risk checks."""

    name: str = "base"
    severity: str = "ERROR"

    @abstractmethod
    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        pass


class PositionLimitCheck(RiskCheck):
    """Check single position size limit."""
    name = "position_limit"

    def __init__(self, limits: RiskLimits):
        self.limits = limits

    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        if order.side == OrderSide.SELL:
            return RiskCheckResult(True, "Sell orders reduce position")

        # Find existing position
        existing_qty = 0.0
        for pos in positions:
            if pos.symbol == order.symbol:
                existing_qty = pos.quantity
                break

        # Estimate fill price
        est_price = order.price or (market_data.get_mid_price(order.symbol) if market_data else 0)
        if est_price <= 0:
            return RiskCheckResult(True, "Cannot estimate price")

        new_position_value = (existing_qty + order.quantity) * est_price
        position_pct = new_position_value / account.total_value if account.total_value > 0 else 0

        if position_pct > self.limits.max_position_pct:
            return RiskCheckResult(
                False,
                f"Position limit exceeded: {position_pct:.2%} > {self.limits.max_position_pct:.2%}",
                "ERROR",
                {"symbol": order.symbol, "current_pct": position_pct, "limit": self.limits.max_position_pct}
            )

        return RiskCheckResult(True, f"Position OK: {position_pct:.2%}")


class SectorConcentrationCheck(RiskCheck):
    """Check sector concentration limit."""
    name = "sector_concentration"

    def __init__(self, limits: RiskLimits, sector_map: dict[str, str]):
        self.limits = limits
        self.sector_map = sector_map

    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        if order.side == OrderSide.SELL:
            return RiskCheckResult(True, "Sell orders reduce concentration")

        sector = self.sector_map.get(order.symbol)
        if not sector:
            return RiskCheckResult(True, "Sector unknown")

        if sector in self.limits.forbidden_sectors:
            return RiskCheckResult(False, f"Sector {sector} is forbidden", "ERROR")

        # Calculate current sector exposure
        sector_value = 0.0
        est_price = order.price or (market_data.get_mid_price(order.symbol) if market_data else 0)
        order_value = order.quantity * est_price

        for pos in positions:
            if self.sector_map.get(pos.symbol) == sector:
                sector_value += pos.market_value

        new_sector_value = sector_value + order_value
        sector_pct = new_sector_value / account.total_value if account.total_value > 0 else 0

        if sector_pct > self.limits.max_sector_pct:
            return RiskCheckResult(
                False,
                f"Sector concentration exceeded: {sector} {sector_pct:.2%} > {self.limits.max_sector_pct:.2%}",
                "ERROR",
                {"sector": sector, "current_pct": sector_pct, "limit": self.limits.max_sector_pct}
            )

        return RiskCheckResult(True, f"Sector {sector} OK: {sector_pct:.2%}")


class LeverageCheck(RiskCheck):
    """Check portfolio leverage."""
    name = "leverage"

    def __init__(self, limits: RiskLimits):
        self.limits = limits

    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        if order.side == OrderSide.SELL:
            return RiskCheckResult(True, "Sell orders reduce leverage")

        est_price = order.price or (market_data.get_mid_price(order.symbol) if market_data else 0)
        order_value = order.quantity * est_price

        account.total_value + (order_value if order.side == OrderSide.BUY else -order_value)
        new_gross = sum(abs(p.market_value) for p in positions) + order_value
        leverage = new_gross / account.total_value if account.total_value > 0 else 0

        if leverage > self.limits.max_leverage:
            return RiskCheckResult(
                False,
                f"Leverage exceeded: {leverage:.2f}x > {self.limits.max_leverage:.2f}x",
                "ERROR",
                {"current_leverage": leverage, "limit": self.limits.max_leverage}
            )

        return RiskCheckResult(True, f"Leverage OK: {leverage:.2f}x")


class TurnoverCheck(RiskCheck):
    """Check daily turnover limit."""
    name = "turnover"

    def __init__(self, limits: RiskLimits):
        self.limits = limits
        self._daily_turnover = 0.0
        self._last_reset = datetime.now().date()

    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        del positions
        # Reset daily counter
        today = datetime.now().date()
        if today != self._last_reset:
            self._daily_turnover = 0.0
            self._last_reset = today

        est_price = order.price or (market_data.get_mid_price(order.symbol) if market_data else 0)
        order_value = order.quantity * est_price

        new_turnover = self._daily_turnover + order_value
        turnover_pct = new_turnover / account.total_value if account.total_value > 0 else 0

        if turnover_pct > self.limits.max_turnover_daily:
            return RiskCheckResult(
                False,
                f"Daily turnover limit exceeded: {turnover_pct:.2%} > {self.limits.max_turnover_daily:.2%}",
                "ERROR",
                {"current_turnover": turnover_pct, "limit": self.limits.max_turnover_daily}
            )

        return RiskCheckResult(True, f"Turnover OK: {turnover_pct:.2%}")


class PriceLimitCheck(RiskCheck):
    """Check price limits (涨跌停)."""
    name = "price_limit"

    def __init__(self, limits: RiskLimits):
        self.limits = limits

    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        del account, positions
        if order.order_type == OrderType.MARKET:
            return RiskCheckResult(True, "Market order")

        if not order.price:
            return RiskCheckResult(True, "No limit price")

        if not market_data or not hasattr(market_data, 'get_limit_prices'):
            return RiskCheckResult(True, "Cannot check price limits")

        limit_up, limit_down = market_data.get_limit_prices(order.symbol)
        if not limit_up or not limit_down:
            return RiskCheckResult(True, "No price limits")

        buffer = self.limits.price_limit_buffer
        if order.price >= limit_up * (1 - buffer):
            return RiskCheckResult(
                False,
                f"Buy price too close to limit up: {order.price:.2f} >= {limit_up * (1 - buffer):.2f}",
                "ERROR",
                {"order_price": order.price, "limit_up": limit_up}
            )

        if order.price <= limit_down * (1 + buffer):
            return RiskCheckResult(
                False,
                f"Sell price too close to limit down: {order.price:.2f} <= {limit_down * (1 + buffer):.2f}",
                "ERROR",
                {"order_price": order.price, "limit_down": limit_down}
            )

        return RiskCheckResult(True, "Price limit OK")


class LiquidityCheck(RiskCheck):
    """Check market liquidity (ADV)."""
    name = "liquidity"

    def __init__(self, limits: RiskLimits):
        self.limits = limits

    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        del account, positions
        if not market_data or not hasattr(market_data, 'get_adv'):
            return RiskCheckResult(True, "Cannot check liquidity")

        adv = market_data.get_adv(order.symbol)
        if adv is None or adv < self.limits.min_liquidity_adv:
            return RiskCheckResult(
                False,
                f"Insufficient liquidity: ADV={adv} < {self.limits.min_liquidity_adv}",
                "WARNING",
                {"adv": adv, "min_adv": self.limits.min_liquidity_adv}
            )

        # Check order size vs ADV
        est_price = order.price or (market_data.get_mid_price(order.symbol) if market_data else 0)
        order_value = order.quantity * est_price
        adv_value = adv * (market_data.get_mid_price(order.symbol) if market_data else 0)

        if adv_value > 0:
            participation = order_value / adv_value
            if participation > self.limits.max_order_size_pct:
                return RiskCheckResult(
                    False,
                    f"Order size exceeds max participation: {participation:.2%} > {self.limits.max_order_size_pct:.2%}",
                    "ERROR",
                    {"participation": participation, "limit": self.limits.max_order_size_pct}
                )

        return RiskCheckResult(True, "Liquidity OK")


class BlacklistCheck(RiskCheck):
    """Check symbol blacklist/whitelist."""
    name = "blacklist"

    def __init__(self, limits: RiskLimits):
        self.limits = limits

    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        del account, positions, market_data
        if order.symbol in self.limits.blacklist:
            return RiskCheckResult(
                False,
                f"Symbol {order.symbol} is blacklisted",
                "ERROR",
                {"symbol": order.symbol}
            )

        if self.limits.whitelist and order.symbol not in self.limits.whitelist:
            return RiskCheckResult(
                False,
                f"Symbol {order.symbol} not in whitelist",
                "ERROR",
                {"symbol": order.symbol}
            )

        return RiskCheckResult(True, "Symbol allowed")


class SelfTradePreventionCheck(RiskCheck):
    """Prevent self-trade (wash trading)."""
    name = "self_trade_prevention"

    def check(self, order: Order, account: AccountInfo, positions: list, market_data: Any) -> RiskCheckResult:
        del order, account, positions, market_data
        # Check if opposite side order exists for same symbol
        # This would need access to order book - simplified check
        return RiskCheckResult(True, "Self-trade prevention not implemented")


class PreTradeRiskController:
    """Main pre-trade risk controller."""

    def __init__(self, limits: RiskLimits | None = None, sector_map: dict[str, str] | None = None):
        self.limits = limits or RiskLimits()
        self.sector_map = sector_map or {}
        self.checks: list[RiskCheck] = [
            BlacklistCheck(self.limits),
            PositionLimitCheck(self.limits),
            SectorConcentrationCheck(self.limits, self.sector_map),
            LeverageCheck(self.limits),
            TurnoverCheck(self.limits),
            PriceLimitCheck(self.limits),
            LiquidityCheck(self.limits),
        ]
        self._callbacks: dict[str, list[Callable]] = {"on_reject": []}

    def add_check(self, check: RiskCheck) -> None:
        self.checks.append(check)

    def remove_check(self, name: str) -> None:
        self.checks = [c for c in self.checks if c.name != name]

    def check_order(self, order, account: AccountInfo, positions: list, market_data: Any) -> tuple[bool, list[RiskCheckResult]]:
        """Run all risk checks on an order."""
        results = []
        for check in self.checks:
            try:
                result = check.check(order, account, positions, market_data)
                results.append(result)
                if not result.passed and result.severity in ("ERROR", "CRITICAL"):
                    # Continue checking but will reject
                    pass
            except Exception as e:
                results.append(RiskCheckResult(False, f"Check {check.name} failed: {e}", "CRITICAL"))

        passed = all(r.passed for r in results)
        if not passed:
            self._emit_reject(order, results)

        return passed, results

    def on_reject(self, callback: Callable) -> None:
        self._callbacks["on_reject"].append(callback)

    def _emit_reject(self, order, results: list) -> None:
        for cb in self._callbacks.get("on_reject", []):
            with contextlib.suppress(Exception):
                cb(order, results)

    def get_limit_usage(self, account: AccountInfo, positions: list) -> dict[str, float]:
        """Get current usage of limits."""
        usage = {}

        # Position limits
        max_pos_pct = 0.0
        for pos in positions:
            pct = pos.market_value / account.total_value if account.total_value > 0 else 0
            max_pos_pct = max(max_pos_pct, pct)
        usage["max_position_pct"] = max_pos_pct

        # Sector concentration
        sector_values = {}
        for pos in positions:
            sector = self.sector_map.get(pos.symbol, "Unknown")
            sector_values[sector] = sector_values.get(sector, 0) + pos.market_value
        max_sector_pct = max((v / account.total_value for v in sector_values.values()), default=0)
        usage["max_sector_pct"] = max_sector_pct

        # Leverage
        gross = sum(abs(p.market_value) for p in self.account.positions) if hasattr(self, 'account') else 0
        usage["leverage"] = gross / account.total_value if account.total_value > 0 else 0

        return usage


def create_risk_controller(
    max_position_pct: float = 0.10,
    max_sector_pct: float = 0.30,
    max_leverage: float = 1.0,
    max_turnover_daily: float = 2.0,
    blacklist: list[str] | None = None,
    whitelist: list[str] | None = None,
    sector_map: dict[str, str] | None = None,
) -> PreTradeRiskController:
    """Factory function to create risk controller with common settings."""
    limits = RiskLimits(
        max_position_pct=max_position_pct,
        max_sector_pct=max_sector_pct,
        max_leverage=max_leverage,
        max_turnover_daily=max_turnover_daily,
        blacklist=blacklist or [],
        whitelist=whitelist or [],
    )
    return PreTradeRiskController(limits, sector_map)
