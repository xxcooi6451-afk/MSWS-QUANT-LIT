"""Derivatives strategies: volatility arbitrage, basis, calendar spread."""
from __future__ import annotations

from .basis import signals as signals_basis
from .calendar_spread import signals as signals_calendar_spread
from .vol_arbitrage import signals as signals_vol_arbitrage

__all__ = [
    "signals_vol_arbitrage",
    "signals_basis",
    "signals_calendar_spread",
]
