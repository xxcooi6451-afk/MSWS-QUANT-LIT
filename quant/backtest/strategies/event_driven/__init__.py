"""Event-driven strategy framework."""
from __future__ import annotations

from .detectors import (
    detect_dividend_events,
    detect_earnings_events,
    detect_index_rebalance_events,
)
from .event_strategy import (
    EventDrivenConfig,
    EventDrivenStrategy,
    create_event_driven_strategy,
)
from .events import Event, EventCalendar, EventType

__all__ = [
    "Event",
    "EventCalendar",
    "EventType",
    "detect_earnings_events",
    "detect_dividend_events",
    "detect_index_rebalance_events",
    "EventDrivenConfig",
    "EventDrivenStrategy",
    "create_event_driven_strategy",
]
