"""Money Management Module.

Implements various position sizing algorithms:
  - Fixed Fractional: Risk fixed % of equity per trade
  - Kelly Criterion: Optimal bet size based on win rate and payoff ratio
  - Volatility Targeting: Size positions to target portfolio volatility
  - CPPI: Constant Proportion Portfolio Insurance
  - Risk Parity: Equal risk contribution across assets
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PositionSizeResult:
    """Result of position sizing calculation."""
    size_pct: float           # Position size as % of equity (0-1)
    size_units: float         # Position size in units/shares
    risk_amount: float        # Amount at risk
    metadata: dict[str, Any]  # Additional info


class MoneyManager(ABC):
    """Abstract base class for money management algorithms."""

    @abstractmethod
    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_price: float | None = None,
        **kwargs
    ) -> PositionSizeResult:
        """Calculate position size for a trade.

        Args:
            equity: Current account equity
            entry_price: Planned entry price
            stop_price: Stop loss price (optional, for risk-based sizing)
            **kwargs: Additional parameters specific to each method

        Returns:
            PositionSizeResult with size_pct, size_units, risk_amount
        """


class FixedFractional(MoneyManager):
    """Fixed Fractional Position Sizing.

    Risks a fixed percentage of equity on each trade.
    If stop_price provided, calculates size to risk exactly that %.
    Otherwise uses fixed position size %.
    """

    def __init__(self, risk_pct: float = 0.02, max_position_pct: float = 1.0):
        """
        Args:
            risk_pct: % of equity to risk per trade (default 2%)
            max_position_pct: Maximum position size as % of equity (default 100%)
        """
        self.risk_pct = risk_pct
        self.max_position_pct = max_position_pct

    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_price: float | None = None,
        **kwargs
    ) -> PositionSizeResult:
        if stop_price is not None and entry_price > 0:
            risk_per_unit = abs(entry_price - stop_price)
            if risk_per_unit > 0:
                risk_amount = equity * self.risk_pct
                size_units = risk_amount / risk_per_unit
                size_pct = min((size_units * entry_price) / equity, self.max_position_pct)
                size_units = (equity * size_pct) / entry_price
            else:
                size_pct = 0.0
                size_units = 0.0
                risk_amount = 0.0
        else:
            size_pct = self.max_position_pct
            size_units = (equity * size_pct) / entry_price if entry_price > 0 else 0.0
            risk_amount = equity * self.risk_pct

        return PositionSizeResult(
            size_pct=size_pct,
            size_units=size_units,
            risk_amount=risk_amount,
            metadata={"method": "fixed_fractional", "risk_pct": self.risk_pct}
        )


class KellyCriterion(MoneyManager):
    """Kelly Criterion Position Sizing.

    Optimal bet size: f* = p - q/b = p - (1-p)/b
    where p = win probability, b = win/loss ratio

    In practice, fractional Kelly (e.g., 1/4 or 1/2 Kelly) is used
    to reduce volatility and account for estimation error.
    """

    def __init__(
        self,
        win_rate: float = 0.55,
        avg_win: float = 0.10,
        avg_loss: float = 0.05,
        fraction: float = 0.25,
        max_position_pct: float = 1.0,
    ):
        """
        Args:
            win_rate: Historical win rate (0-1)
            avg_win: Average win as % (e.g., 0.10 = 10%)
            avg_loss: Average loss as % (e.g., 0.05 = 5%)
            fraction: Kelly fraction (1.0 = full, 0.5 = half, 0.25 = quarter)
            max_position_pct: Maximum position size as % of equity
        """
        self.win_rate = win_rate
        self.avg_win = avg_win
        self.avg_loss = avg_loss
        self.fraction = fraction
        self.max_position_pct = max_position_pct

    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_price: float | None = None,
        **kwargs
    ) -> PositionSizeResult:
        # Allow runtime override
        win_rate = kwargs.get("win_rate", self.win_rate)
        avg_win = kwargs.get("avg_win", self.avg_win)
        avg_loss = kwargs.get("avg_loss", self.avg_loss)
        fraction = kwargs.get("fraction", self.fraction)

        if not 0 < win_rate < 1:
            raise ValueError("win_rate must be in (0, 1)")
        if avg_win <= 0 or avg_loss <= 0:
            raise ValueError("avg_win and avg_loss must be > 0")

        # Kelly formula: f* = p - (1-p)/R where R = avg_win/avg_loss
        r = avg_win / avg_loss
        kelly_full = win_rate - (1 - win_rate) / r
        kelly_adjusted = max(0.0, kelly_full * fraction)
        size_pct = min(kelly_adjusted, self.max_position_pct)

        size_units = (equity * size_pct) / entry_price if entry_price > 0 else 0.0
        risk_amount = equity * size_pct * (self.avg_loss if stop_price is None else
                     abs(entry_price - stop_price) / entry_price)

        return PositionSizeResult(
            size_pct=size_pct,
            size_units=size_units,
            risk_amount=risk_amount,
            metadata={
                "method": "kelly",
                "kelly_full": kelly_full,
                "kelly_fraction": fraction,
                "win_rate": win_rate,
                "avg_win": avg_win,
                "avg_loss": avg_loss,
            }
        )


class VolatilityTargeting(MoneyManager):
    """Volatility Targeting Position Sizing.

    Scales position size to target a specific portfolio volatility.
    Size = target_vol / (asset_vol * sqrt(holding_period))
    """

    def __init__(
        self,
        target_annual_vol: float = 0.15,
        lookback_period: int = 20,
        max_leverage: float = 2.0,
    ):
        """
        Args:
            target_annual_vol: Target annualized portfolio volatility (e.g., 0.15 = 15%)
            lookback_period: Period for volatility estimation
            max_leverage: Maximum leverage allowed
        """
        self.target_annual_vol = target_annual_vol
        self.lookback_period = lookback_period
        self.max_leverage = max_leverage

    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_price: float | None = None,
        returns: np.ndarray | None = None,
        **kwargs
    ) -> PositionSizeResult:
        if returns is None or len(returns) < self.lookback_period:
            # Fallback to fixed fractional
            return FixedFractional(0.02, self.max_leverage).calculate_position_size(
                equity, entry_price, stop_price, **kwargs
            )

        # Estimate daily volatility
        recent_returns = returns[-self.lookback_period:]
        daily_vol = np.std(recent_returns, ddof=1)
        annual_vol = daily_vol * np.sqrt(252)

        if annual_vol <= 0:
            size_pct = 1.0 / self.max_leverage
        else:
            # Size to target volatility
            size_pct = self.target_annual_vol / annual_vol
            size_pct = min(size_pct, self.max_leverage)
            size_pct = max(size_pct, 0.0)

        size_units = (equity * size_pct) / entry_price if entry_price > 0 else 0.0
        risk_amount = equity * size_pct * (daily_vol * np.sqrt(252) if stop_price is None else
                     abs(entry_price - stop_price) / entry_price)

        return PositionSizeResult(
            size_pct=size_pct,
            size_units=size_units,
            risk_amount=risk_amount,
            metadata={
                "method": "volatility_targeting",
                "target_vol": self.target_annual_vol,
                "estimated_vol": annual_vol,
                "lookback": self.lookback_period,
            }
        )


class CPPI(MoneyManager):
    """Constant Proportion Portfolio Insurance (CPPI).

    Dynamic allocation between risky and risk-free assets.
    Cushion = (Portfolio Value - Floor) / Portfolio Value
    Risky Allocation = Multiplier * Cushion
    """

    def __init__(
        self,
        floor_pct: float = 0.80,
        multiplier: float = 4.0,
        risk_free_rate: float = 0.02,
    ):
        """
        Args:
            floor_pct: Floor as % of initial capital (e.g., 0.80 = 80% protection)
            multiplier: CPPI multiplier (higher = more aggressive)
            risk_free_rate: Annual risk-free rate for floor growth
        """
        self.floor_pct = floor_pct
        self.multiplier = multiplier
        self.risk_free_rate = risk_free_rate
        self._initial_equity: float | None = None
        self._floor_value: float | None = None

    def reset(self, initial_equity: float):
        """Reset floor based on initial equity."""
        self._initial_equity = initial_equity
        self._floor_value = initial_equity * self.floor_pct

    def update_floor(self, days_elapsed: int):
        """Grow floor at risk-free rate."""
        if self._floor_value is not None:
            daily_rate = (1 + self.risk_free_rate) ** (1/252) - 1
            self._floor_value *= (1 + daily_rate) ** days_elapsed

    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_price: float | None = None,
        **kwargs
    ) -> PositionSizeResult:
        if self._floor_value is None:
            self.reset(equity)

        cushion = (equity - self._floor_value) / equity if equity > 0 else 0.0
        cushion = max(0.0, cushion)
        risky_allocation = self.multiplier * cushion
        risky_allocation = min(risky_allocation, 1.0)  # Cap at 100%
        risky_allocation = max(risky_allocation, 0.0)

        size_pct = risky_allocation
        size_units = (equity * size_pct) / entry_price if entry_price > 0 else 0.0
        risk_amount = equity * size_pct

        return PositionSizeResult(
            size_pct=size_pct,
            size_units=size_units,
            risk_amount=risk_amount,
            metadata={
                "method": "cppi",
                "floor_value": self._floor_value,
                "cushion": cushion,
                "multiplier": self.multiplier,
            }
        )


class RiskParity(MoneyManager):
    """Risk Parity Position Sizing (single asset version).

    For single asset, reduces to volatility targeting.
    For multi-asset, equalizes risk contribution across assets.
    """

    def __init__(
        self,
        target_risk_pct: float = 0.10,
        lookback_period: int = 60,
    ):
        """
        Args:
            target_risk_pct: Target risk per asset as % of equity
            lookback_period: Period for covariance estimation
        """
        self.target_risk_pct = target_risk_pct
        self.lookback_period = lookback_period

    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_price: float | None = None,
        returns: np.ndarray | None = None,
        **kwargs
    ) -> PositionSizeResult:
        # Single asset risk parity = volatility targeting.
        # A 股现货无杠杆：与 risk -> portfolio 交接契约一致，仓位上限 100%。
        vt = VolatilityTargeting(
            target_annual_vol=self.target_risk_pct * np.sqrt(252),
            lookback_period=self.lookback_period,
            max_leverage=1.0,
        )
        result = vt.calculate_position_size(equity, entry_price, stop_price,
                                           returns=returns, **kwargs)
        result.metadata["method"] = "risk_parity"
        return result


# Factory function
def create_money_manager(method: str, **params) -> MoneyManager:
    """Factory to create money manager instances.

    Args:
        method: One of "fixed_fractional", "kelly", "volatility_targeting",
                "cppi", "risk_parity"
        **params: Parameters for the specific method

    Returns:
        MoneyManager instance
    """
    managers = {
        "fixed_fractional": FixedFractional,
        "kelly": KellyCriterion,
        "volatility_targeting": VolatilityTargeting,
        "cppi": CPPI,
        "risk_parity": RiskParity,
    }
    if method not in managers:
        raise ValueError(f"Unknown method: {method}. Available: {list(managers.keys())}")
    return managers[method](**params)


# Backward compatibility
def position_size(params: dict | None = None) -> float:
    """Legacy Kelly position size function (from position_sizing.py)."""
    p = {"win_rate": 0.55, "avg_win": 0.10, "avg_loss": 0.05, "fraction": 0.25}
    if params:
        p.update(params)
    w = float(p["win_rate"])
    win_amt = float(p["avg_win"])
    loss_amt = float(p["avg_loss"])
    fraction = float(p["fraction"])

    if not 0 < w < 1:
        raise ValueError("胜率必须在 (0, 1) 之间")
    if win_amt <= 0 or loss_amt <= 0:
        raise ValueError("盈亏金额必须 > 0")

    r = win_amt / loss_amt
    kelly = w - (1 - w) / r
    adjusted = max(0.0, kelly * fraction)
    return min(1.0, adjusted)
