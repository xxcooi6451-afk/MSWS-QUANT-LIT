"""Execution Algorithms.

Smart order execution algorithms:
  - TWAP (Time-Weighted Average Price)
  - VWAP (Volume-Weighted Average Price)
  - POV (Percentage of Volume)
  - Implementation Shortfall (IS)
  - Adaptive (ML-based)
  - Iceberg / Hidden orders
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from ..brokers import BrokerAdapter, ExecutionReport, Order, OrderSide, OrderType


class AlgorithmType(StrEnum):
    TWAP = "twap"
    VWAP = "vwap"
    POV = "pov"
    IMPLEMENTATION_SHORTFALL = "implementation_shortfall"
    ADAPTIVE = "adaptive"
    ICEBERG = "iceberg"
    SNIPER = "sniper"


@dataclass
class AlgorithmConfig:
    """Configuration for execution algorithm."""
    algorithm: AlgorithmType
    symbol: str
    side: str
    total_quantity: float
    start_time: datetime | None = None
    end_time: datetime | None = None
    max_participation: float = 0.20  # Max % of volume
    min_order_size: float = 100
    max_order_size: float | None = None
    limit_price: float | None = None
    urgency: float = 0.5  # 0=passive, 1=urgent
    risk_aversion: float = 0.5
    custom_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Slice:
    """Single execution slice."""
    quantity: float
    price: float | None
    order_type: str
    scheduled_time: datetime
    urgency: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AlgorithmResult:
    """Result of algorithm execution."""
    algorithm: AlgorithmType
    symbol: str
    side: str
    target_quantity: float
    filled_quantity: float
    avg_price: float | None
    total_cost: float
    slippage_bps: float
    execution_time: timedelta
    slices_executed: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def fill_rate(self) -> float:
        return self.filled_quantity / self.target_quantity if self.target_quantity > 0 else 0.0


class ExecutionAlgorithm(ABC):
    """Abstract base class for execution algorithms."""

    def __init__(self, config: AlgorithmConfig, broker: BrokerAdapter, market_data_provider: Any = None):
        self.config = config
        self.broker = broker
        self.market_data = market_data_provider
        self.slices: list[Slice] = []
        self.fills: list[dict] = []
        self.start_time = datetime.now()
        self.end_time: datetime | None = None
        self._cancelled = False

    @abstractmethod
    def generate_slices(self) -> list[Slice]:
        """Generate execution slices based on algorithm logic."""

    @abstractmethod
    def execute_slice(self, slice: Slice) -> ExecutionReport:
        """Execute a single slice."""

    def run(self, progress_callback: Callable[[float], None] | None = None) -> AlgorithmResult:
        """Run the execution algorithm."""
        self.slices = self.generate_slices()
        total_filled = 0.0
        total_cost = 0.0
        slices_executed = 0

        for i, slice in enumerate(self.slices):
            if self._cancelled:
                break

            # Wait until scheduled time
            if slice.scheduled_time > datetime.now():
                wait_seconds = (slice.scheduled_time - datetime.now()).total_seconds()
                if wait_seconds > 0:
                    time.sleep(min(wait_seconds, 60))  # Cap wait at 60s

            if self._cancelled:
                break

            # Execute slice
            order = self._create_order_from_slice(slice)
            report = self.broker.place_order(order)

            if report.status in ("filled", "partial"):
                filled = order.filled_qty
                cost = filled * (order.avg_fill_price or 0)
                total_filled += filled
                total_cost += cost
                slices_executed += 1

                self.fills.append({
                    "slice_index": slices_executed,
                    "quantity": filled,
                    "price": order.avg_fill_price,
                    "timestamp": datetime.now(),
                })

            if progress_callback:
                progress_callback((i + 1) / len(self.slices))

        self.end_time = datetime.now()
        avg_price = total_cost / total_filled if total_filled > 0 else None

        # Calculate slippage vs arrival price
        arrival_price = self._get_arrival_price()
        slippage_bps = 0.0
        if avg_price and arrival_price:
            if self.config.side == "buy":
                slippage_bps = (avg_price - arrival_price) / arrival_price * 10000
            else:
                slippage_bps = (arrival_price - avg_price) / arrival_price * 10000

        return AlgorithmResult(
            algorithm=self.config.algorithm,
            symbol=self.config.symbol,
            side=self.config.side,
            target_quantity=self.config.total_quantity,
            filled_quantity=total_filled,
            avg_price=avg_price,
            total_cost=total_cost,
            slippage_bps=slippage_bps,
            execution_time=self.end_time - self.start_time,
            slices_executed=slices_executed,
            metadata={
                "arrival_price": arrival_price,
                "total_slices": len(self.slices),
            }
        )

    def _create_order_from_slice(self, slice: Slice) -> Order:
        """Create order from slice."""
        from ..brokers import Order
        return Order(
            symbol=self.config.symbol,
            side=OrderSide(self.config.side),
            order_type=OrderType(slice.order_type),
            quantity=slice.quantity,
            price=slice.price,
        )

    def _get_arrival_price(self) -> float | None:
        """Get arrival price (mid-price at start)."""
        if self.market_data:
            try:
                return self.market_data.get_mid_price(self.config.symbol)
            except Exception:
                pass
        return None

    def cancel(self) -> None:
        self._cancelled = True


class TWAPAlgorithm(ExecutionAlgorithm):
    """Time-Weighted Average Price algorithm.

    Executes equal-sized slices at regular time intervals.
    """

    def generate_slices(self) -> list[Slice]:
        if not self.config.start_time or not self.config.end_time:
            raise ValueError("TWAP requires start_time and end_time")

        duration = self.config.end_time - self.config.start_time
        n_slices = max(1, int(duration.total_seconds() / 300))  # 5-min slices
        slice_qty = self.config.total_quantity / n_slices

        slices = []
        for i in range(n_slices):
            scheduled = self.config.start_time + timedelta(seconds=i * duration.total_seconds() / n_slices)
            slices.append(Slice(
                quantity=slice_qty,
                price=None,
                order_type="market",
                scheduled_time=scheduled,
                urgency=self.config.urgency,
            ))
        return slices

    def execute_slice(self, slice: Slice) -> ExecutionReport:
        order = self._create_order_from_slice(slice)
        return self.broker.place_order(order)


class VWAPAlgorithm(ExecutionAlgorithm):
    """Volume-Weighted Average Price algorithm.

    Executes according to historical volume profile.
    """

    def __init__(self, config: AlgorithmConfig, broker: BrokerAdapter, market_data_provider: Any = None, volume_profile: pd.Series | None = None):
        super().__init__(config, broker, market_data_provider)
        self.volume_profile = volume_profile  # Normalized volume per time bucket

    def generate_slices(self) -> list[Slice]:
        if not self.config.start_time or not self.config.end_time:
            raise ValueError("VWAP requires start_time and end_time")

        if self.volume_profile is None:
            # Generate default U-shaped volume profile
            self.volume_profile = self._generate_default_profile()

        duration = self.config.end_time - self.config.start_time
        n_buckets = len(self.volume_profile)
        bucket_duration = duration / n_buckets

        slices = []
        for i, vol_pct in enumerate(self.volume_profile):
            if vol_pct <= 0:
                continue
            scheduled = self.config.start_time + timedelta(seconds=i * bucket_duration.total_seconds())
            slice_qty = self.config.total_quantity * vol_pct
            slices.append(Slice(
                quantity=slice_qty,
                price=None,
                order_type="market",
                scheduled_time=scheduled,
                urgency=self.config.urgency,
            ))
        return slices

    def _generate_default_profile(self) -> pd.Series:
        """Generate U-shaped volume profile."""
        n = 20  # 20 buckets for 6.5 hours = ~19.5 min each
        # U-shape: high at open/close, low at midday
        x = np.linspace(-1, 1, n)
        profile = 0.5 + 0.5 * x**2  # U-shape
        profile = profile / profile.sum()
        return pd.Series(profile)

    def execute_slice(self, slice: Slice) -> ExecutionReport:
        order = self._create_order_from_slice(slice)
        return self.broker.place_order(order)


class POVAlgorithm(ExecutionAlgorithm):
    """Percentage of Volume algorithm.

    Executes at a target participation rate of market volume.
    """

    def __init__(self, config: AlgorithmConfig, broker: BrokerAdapter, market_data_provider: Any = None, target_pov: float = 0.10):
        super().__init__(config, broker, market_data_provider)
        self.target_pov = target_pov
        self._last_volume = 0

    def generate_slices(self) -> list[Slice]:
        # POV doesn't pre-schedule slices; it reacts to market volume
        # Return a single slice that will be re-evaluated
        return [Slice(
            quantity=self.config.total_quantity,
            price=None,
            order_type="market",
            scheduled_time=self.config.start_time or datetime.now(),
            urgency=self.config.urgency,
        )]

    def execute_slice(self, slice: Slice) -> ExecutionReport:
        # POV reacts to real-time volume
        # This is a simplified version - real POV would continuously monitor volume
        order = self._create_order_from_slice(slice)
        order.quantity = min(slice.quantity, self._calculate_pov_quantity())
        return self.broker.place_order(order)

    def _calculate_pov_quantity(self) -> float:
        """Calculate order size based on recent volume."""
        if self.market_data and hasattr(self.market_data, 'get_recent_volume'):
            recent_vol = self.market_data.get_recent_volume(self.config.symbol)
            return recent_vol * self.target_pov
        return self.config.min_order_size

class ImplementationShortfallAlgorithm(ExecutionAlgorithm):
    """Implementation Shortfall (IS) algorithm.

    Minimizes expected cost of trading vs arrival price.
    Uses Almgren-Chriss model for optimal execution trajectory.
    """

    def __init__(self, config: AlgorithmConfig, broker: BrokerAdapter, market_data_provider: Any = None, sigma: float = 0.02, eta: float = 0.1):
        super().__init__(config, broker, market_data_provider)
        self.sigma = sigma  # Daily volatility
        self.eta = eta      # Market impact parameter
        self.arrival_price = None

    def generate_slices(self) -> list[Slice]:
        if not self.config.start_time or not self.config.end_time:
            raise ValueError("IS requires start_time and end_time")

        self.arrival_price = self._get_arrival_price()
        if not self.arrival_price:
            # Fallback to mid-price
            self.arrival_price = self._get_arrival_price()

        T = (self.config.end_time - self.config.start_time).total_seconds() / 3600 / 24  # Days
        if T <= 0:
            T = 1/24  # Minimum 1 hour

        # Almgren-Chriss optimal trajectory
        # X(t) = X * (sinh(k*(T-t)) / sinh(k*T))
        # where k = sqrt(2 * lambda * sigma^2 / eta)
        lambda_risk = self.config.risk_aversion
        k = np.sqrt(2 * lambda_risk * self.sigma**2 / self.eta) if self.eta > 0 else 1.0

        n_slices = max(1, int(T * 24 / 0.5))  # 30-min slices
        slices = []

        for i in range(n_slices):
            t = i * T / n_slices
            if i == n_slices - 1:
                # Last slice gets remaining
                remaining = self.config.total_quantity - sum(s.quantity for s in slices)
                slice_qty = max(remaining, 0)
            else:
                # Optimal trading rate
                sinh_kT = np.sinh(k * T)
                sinh_kt = np.sinh(k * (T - t))
                if sinh_kT > 0:
                    slice_qty = self.config.total_quantity * (sinh_kt / sinh_kT) * (T / n_slices)
                else:
                    slice_qty = self.config.total_quantity / n_slices

            scheduled = self.config.start_time + timedelta(seconds=i * (self.config.end_time - self.config.start_time).total_seconds() / n_slices)

            slices.append(Slice(
                quantity=max(slice_qty, self.config.min_order_size),
                price=None,
                order_type="market",
                scheduled_time=scheduled,
                urgency=self.config.urgency,
            ))

        return slices

    def execute_slice(self, slice: Slice) -> ExecutionReport:
        order = self._create_order_from_slice(slice)
        return self.broker.place_order(order)


class IcebergAlgorithm(ExecutionAlgorithm):
    """Iceberg / Hidden Order algorithm.

    Shows only a small portion of the total order.
    """

    def __init__(self, config: AlgorithmConfig, broker: BrokerAdapter, market_data_provider: Any = None, display_qty: float | None = None):
        super().__init__(config, broker, market_data_provider)
        self.display_qty = display_qty or config.max_order_size or config.total_quantity * 0.1

    def generate_slices(self) -> list[Slice]:
        n_slices = max(1, int(self.config.total_quantity / self.display_qty))
        slice_qty = self.config.total_quantity / n_slices

        slices = []
        for i in range(n_slices):
            scheduled = self.config.start_time or datetime.now()
            slices.append(Slice(
                quantity=min(self.display_qty, self.config.total_quantity - i * slice_qty),
                price=None,
                order_type="limit" if self.config.limit_price else "market",
                scheduled_time=scheduled + timedelta(seconds=i * 30),
                urgency=self.config.urgency,
            ))
        return slices

    def execute_slice(self, slice: Slice) -> ExecutionReport:
        order = self._create_order_from_slice(slice)
        # In real implementation, would use iceberg/hidden order type
        return self.broker.place_order(order)


class AlgorithmFactory:
    """Factory for creating execution algorithms."""

    _algorithms: dict[AlgorithmType, type[ExecutionAlgorithm]] = {
        AlgorithmType.TWAP: TWAPAlgorithm,
        AlgorithmType.VWAP: VWAPAlgorithm,
        AlgorithmType.POV: POVAlgorithm,
        AlgorithmType.IMPLEMENTATION_SHORTFALL: ImplementationShortfallAlgorithm,
        AlgorithmType.ICEBERG: IcebergAlgorithm,
    }

    @classmethod
    def register(cls, algorithm_type: AlgorithmType, algorithm_class: type[ExecutionAlgorithm]) -> None:
        cls._algorithms[algorithm_type] = algorithm_class

    @classmethod
    def create(cls, config: AlgorithmConfig, broker: BrokerAdapter, market_data_provider: Any = None, **kwargs) -> ExecutionAlgorithm:
        algorithm_class = cls._algorithms.get(config.algorithm)
        if not algorithm_class:
            raise ValueError(f"Unknown algorithm: {config.algorithm}")
        return algorithm_class(config, broker, market_data_provider, **kwargs)

    @classmethod
    def list_algorithms(cls) -> list[AlgorithmType]:
        return list(cls._algorithms.keys())
