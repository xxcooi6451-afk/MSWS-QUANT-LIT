"""Data Provider Adapters.

Unified interface for multiple data sources:
  - TuShare Pro
  - NetEase Finance (163)
  - Sina Finance
  - Tencent Finance
  - TDX (通达信)
  - Local Cache (primary, zero-network)
  - AKShare
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


class DataFrequency(StrEnum):
    """Data frequency."""
    TICK = "tick"
    MINUTE_1 = "1min"
    MINUTE_5 = "5min"
    MINUTE_15 = "15min"
    MINUTE_30 = "30min"
    MINUTE_60 = "60min"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class AdjustType(StrEnum):
    """Price adjustment type."""
    NONE = "none"           # 不复权
    FORWARD = "forward"     # 前复权
    BACKWARD = "backward"   # 后复权


@dataclass
class Bar:
    """Standard bar data."""
    symbol: str
    datetime: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float | None = None
    frequency: DataFrequency = DataFrequency.DAILY
    adjust: AdjustType = AdjustType.NONE

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "datetime": self.datetime,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "amount": self.amount,
            "frequency": self.frequency.value,
            "adjust": self.adjust.value,
        }


@dataclass
class FundamentalData:
    """Fundamental/Financial data."""
    symbol: str
    report_date: pd.Timestamp
    data: dict[str, Any]  # e.g., {"pe": 15.2, "pb": 1.5, "roe": 0.18}


@dataclass
class MarketData:
    """Market-wide data (indices, sectors)."""
    symbol: str
    name: str
    datetime: pd.Timestamp
    close: float
    change_pct: float
    volume: float
    amount: float


class DataProvider(ABC):
    """Abstract base class for data providers."""

    name: str = "base"

    def __init__(self, min_interval_sec: float = 0.0):
        self.min_interval_sec = float(min_interval_sec)
        self.throttled_count = 0
        self._last_request_at = None

    @staticmethod
    def _compat_time():
        """Read the compatibility-facade clock.

        Resolving ``quant.data.provider.time`` at call time keeps the legacy
        monkeypatch seam working (tests replace ``provider.time`` with a fake
        clock) and mirrors ``providers.base.DataProvider``.
        """
        from quant.data import provider
        return provider.time

    def _throttle(self) -> None:
        """Sleep to enforce ``min_interval_sec`` between upstream requests."""
        if self.min_interval_sec <= 0:
            return
        clock = self._compat_time()
        now = clock.monotonic()
        if self._last_request_at is not None:
            elapsed = now - self._last_request_at
            if elapsed < self.min_interval_sec:
                clock.sleep(self.min_interval_sec - elapsed)
                self.throttled_count += 1
        self._last_request_at = clock.monotonic()

    supports_incremental: bool = False
    rate_limit: float = 1.0  # requests per second

    @abstractmethod
    def connect(self, config: dict[str, Any] | None = None) -> bool:
        """Establish connection."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close connection."""

    @abstractmethod
    def get_bars(
        self,
        symbols: list[str],
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        frequency: DataFrequency = DataFrequency.DAILY,
        adjust: AdjustType = AdjustType.FORWARD,
    ) -> dict[str, pd.DataFrame]:
        """
        Get historical bars.

        Returns:
            Dict of symbol -> DataFrame with columns [open, high, low, close, volume, amount]
        """

    @abstractmethod
    def get_latest_bar(self, symbols: list[str]) -> dict[str, Bar]:
        """Get latest bar for symbols."""

    def get_fundamentals(
        self,
        symbols: list[str],
        fields: list[str],
        report_date: str | pd.Timestamp,
    ) -> dict[str, FundamentalData]:
        """Get fundamental data (optional)."""
        del symbols, fields, report_date
        return {}

    def get_market_data(self, symbols: list[str]) -> list[MarketData]:
        """Get market overview data (optional)."""
        del symbols
        return []

    def search_symbols(self, query: str) -> list[dict[str, str]]:
        """Search for symbols by name/code."""
        del query
        return []

    def get_trading_calendar(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> list[pd.Timestamp]:
        """Get trading days."""
        del start_date, end_date
        return []

    def supports_symbol(self, symbol: str) -> bool:
        """Check if symbol is supported."""
        del symbol
        return True

    def is_available(self) -> bool:
        """Whether this provider is currently usable (default True)."""
        return True

    @property
    def provider_id(self) -> str:
        """Unique provider identifier."""
        return self.name


class ProviderRegistry:
    """Registry for data providers."""

    _providers: dict[str, DataProvider] = {}
    _default_provider: str | None = None

    @classmethod
    def register(cls, provider: DataProvider) -> None:
        """Register a provider."""
        cls._providers[provider.name] = provider
        if cls._default_provider is None:
            cls._default_provider = provider.name

    @classmethod
    def get(cls, name: str | None = None) -> DataProvider:
        """Get provider by name."""
        name = name or cls._default_provider
        if name not in cls._providers:
            raise ValueError(f"Provider {name} not registered. Available: {list(cls._providers.keys())}")
        return cls._providers[name]

    @classmethod
    def list_providers(cls) -> list[str]:
        return list(cls._providers.keys())

    @classmethod
    def set_default(cls, name: str) -> None:
        cls._default_provider = name


# Import all providers to register them
from .akshare import AKShareProvider
from .local_cache import LocalCacheProvider
from .netease import NetEaseProvider
from .sina import SinaProvider
from .tencent import TencentProvider
from .tushare import TuShareProvider

# Register built-in providers
ProviderRegistry.register(LocalCacheProvider())
ProviderRegistry.register(NetEaseProvider())
ProviderRegistry.register(SinaProvider())
ProviderRegistry.register(TencentProvider())
ProviderRegistry.register(TuShareProvider())
ProviderRegistry.register(AKShareProvider())
