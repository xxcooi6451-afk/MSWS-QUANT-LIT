"""Event model and PIT-safe event calendar.

An event has two distinct dates:
  - ``available_date``: when the information became public (drives decisions)
  - ``event_date``: when the event itself occurs (e.g. ex-dividend date)

Trading decisions must key off ``available_date`` to avoid look-ahead. The
``EventCalendar`` enforces this: ``available_on(date)`` only returns events
whose ``available_date <= date``.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import pandas as pd

from quant.exceptions import ConfigurationError


class EventType(StrEnum):
    """Supported event categories."""

    EARNINGS = "earnings"
    DIVIDEND = "dividend"
    INDEX_REBALANCE = "index_rebalance"
    SHAREHOLDER_MEETING = "shareholder_meeting"
    M_AND_A = "m_and_a"
    BUYBACK = "buyback"
    GUIDANCE = "guidance"
    CUSTOM = "custom"


@dataclass(frozen=True)
class Event:
    """A single corporate/market event, PIT-tagged.

    Attributes:
        symbol: instrument identifier.
        event_type: one of :class:`EventType` (or a custom string).
        event_date: the calendar date the event occurs.
        available_date: the date the event became publicly known. Defaults to
            ``event_date`` when omitted.
        direction: +1 for a bullish prior, -1 for bearish.
        strength: optional magnitude/score in ``[0, +inf)`` used for ranking.
        metadata: free-form extra fields.
    """

    symbol: str
    event_type: str
    event_date: str
    available_date: str | None = None
    direction: int = 1
    strength: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ConfigurationError("Event.symbol must be non-empty")
        ev = pd.Timestamp(self.event_date)
        if pd.isna(ev):
            raise ConfigurationError(f"Event.event_date invalid: {self.event_date!r}")
        av = pd.Timestamp(self.available_date) if self.available_date else ev
        if pd.isna(av):
            raise ConfigurationError(
                f"Event.available_date invalid: {self.available_date!r}"
            )
        if av > ev:
            raise ConfigurationError(
                f"Event.available_date ({av.date()}) cannot be after "
                f"event_date ({ev.date()})"
            )
        if int(self.direction) not in (-1, 0, 1):
            raise ConfigurationError("Event.direction must be -1, 0, or 1")
        object.__setattr__(self, "event_date", ev.strftime("%Y-%m-%d"))
        object.__setattr__(self, "available_date", av.strftime("%Y-%m-%d"))
        object.__setattr__(self, "direction", int(self.direction))
        object.__setattr__(self, "strength", float(self.strength))


class EventCalendar:
    """PIT-safe collection of :class:`Event`."""

    def __init__(self, events: Iterable[Event] | None = None):
        self._events: list[Event] = []
        self._by_symbol: dict[str, list[Event]] = {}
        if events:
            for ev in events:
                self.add(ev)
        self._sort()

    # -- construction --------------------------------------------------------

    def add(self, event: Event) -> None:
        self._events.append(event)
        self._by_symbol.setdefault(event.symbol, []).append(event)

    def extend(self, events: Iterable[Event]) -> None:
        for ev in events:
            self.add(ev)
        self._sort()

    def _sort(self) -> None:
        self._events.sort(key=lambda e: (e.available_date, e.symbol, e.event_type))
        for sym in self._by_symbol:
            self._by_symbol[sym].sort(key=lambda e: (e.available_date, e.event_type))

    # -- introspection -------------------------------------------------------

    def __len__(self) -> int:
        return len(self._events)

    @property
    def symbols(self) -> list[str]:
        return sorted(self._by_symbol)

    @property
    def event_types(self) -> list[str]:
        return sorted({e.event_type for e in self._events})

    # -- PIT queries ---------------------------------------------------------

    def available_on(
        self,
        date: str | pd.Timestamp,
        *,
        event_types: Iterable[str] | None = None,
        symbols: Iterable[str] | None = None,
        lookback_days: int | None = None,
    ) -> list[Event]:
        """Events known by ``date`` (optionally within ``lookback_days``)."""
        d = pd.Timestamp(date)
        cutoff = d.strftime("%Y-%m-%d")
        floor = None
        if lookback_days is not None:
            floor = (d - pd.Timedelta(days=int(lookback_days))).strftime("%Y-%m-%d")

        type_filter = set(event_types) if event_types is not None else None
        sym_filter = set(symbols) if symbols is not None else None

        out: list[Event] = []
        for ev in self._events:
            if ev.available_date > cutoff:
                continue
            if floor is not None and ev.available_date < floor:
                continue
            if type_filter is not None and ev.event_type not in type_filter:
                continue
            if sym_filter is not None and ev.symbol not in sym_filter:
                continue
            out.append(ev)
        return out

    def for_symbol(self, symbol: str) -> list[Event]:
        return list(self._by_symbol.get(symbol, []))

    def between(self, start: str | pd.Timestamp,
                end: str | pd.Timestamp) -> list[Event]:
        """Events whose available_date falls in ``[start, end]`` (PIT)."""
        s = pd.Timestamp(start).strftime("%Y-%m-%d")
        e = pd.Timestamp(end).strftime("%Y-%m-%d")
        return [ev for ev in self._events if s <= ev.available_date <= e]

    def to_frame(self) -> pd.DataFrame:
        """Export to a tidy DataFrame (useful for research/diagnostics)."""
        if not self._events:
            return pd.DataFrame(
                columns=["symbol", "event_type", "event_date",
                         "available_date", "direction", "strength"]
            )
        return pd.DataFrame([
            {
                "symbol": ev.symbol,
                "event_type": ev.event_type,
                "event_date": ev.event_date,
                "available_date": ev.available_date,
                "direction": ev.direction,
                "strength": ev.strength,
            }
            for ev in self._events
        ])


__all__ = ["Event", "EventCalendar", "EventType"]
