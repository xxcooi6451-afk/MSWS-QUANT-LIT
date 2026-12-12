"""Event-driven strategy: trade around corporate/market events.

Entry rule (default, long-only):
  - An event becomes tradable at the first bar on/after
    ``available_date + entry_lag_days``.
  - The position is held for ``holding_days`` bars, then closed.
  - Among all currently-active events, the top ``max_positions`` by
    ``strength`` (subject to a ``min_strength`` filter) receive equal weight.

Output is ``{sid: [qty_per_bar, ...]}`` aligned to ``prices.index`` — the same
contract consumed by :class:`quant.portfolio.engine.PortfolioEngine`.

A-share engines are long-only (``qty >= 0``), so bearish events only *suppress*
entries rather than opening shorts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError
from quant.portfolio.target_position import build_targets

if TYPE_CHECKING:
    from .events import EventCalendar


@dataclass
class EventDrivenConfig:
    """Configuration for the event-driven strategy."""

    event_types: list[str] = field(default_factory=list)   # empty => all types
    holding_days: int = 20
    entry_lag_days: int = 0
    min_strength: float = 0.0
    max_positions: int = 10
    weight_per_event: float | None = None   # None => equal weight among active
    long_only: bool = True
    cash: float = 1_000_000.0
    lot_size: int = 100
    cooldown_days: int = 0                  # ignore re-entries within N bars of exit


@dataclass
class EventTrade:
    """Diagnostic record of one event-driven trade."""

    symbol: str
    event_type: str
    available_date: str | None
    entry_date: str
    exit_date: str
    strength: float
    direction: int


class EventDrivenStrategy:
    """Long-only event-driven selection strategy."""

    def __init__(self, config: EventDrivenConfig):
        self.config = config
        if config.holding_days <= 0:
            raise ConfigurationError("holding_days must be > 0")
        if config.max_positions <= 0:
            raise ConfigurationError("max_positions must be > 0")
        self.trades: list[EventTrade] = []

    # -- helpers -------------------------------------------------------------

    def _active_windows(
        self, calendar: EventCalendar, dates: pd.DatetimeIndex, universe: set[str]
    ) -> dict[pd.Timestamp, list[tuple[str, float, int, str | None, str]]]:
        """Map each bar date -> list of (symbol, strength, direction, avail, entry)."""
        date_list = list(dates)
        {d: i for i, d in enumerate(date_list)}
        active: dict[pd.Timestamp, list[tuple[str, float, int, str | None, str]]] = {
            d: [] for d in date_list
        }
        types = set(self.config.event_types) if self.config.event_types else None
        lag = int(self.config.entry_lag_days)
        hold = int(self.config.holding_days)
        cooldown = int(self.config.cooldown_days)

        for ev in calendar._events:  # noqa: SLF001 (intentional internal scan, PIT-safe)
            if ev.symbol not in universe:
                continue
            if types is not None and ev.event_type not in types:
                continue
            if ev.direction <= 0 and self.config.long_only:
                continue
            if abs(ev.strength) < self.config.min_strength:
                continue

            avail = pd.Timestamp(ev.available_date)
            # First bar index on/after available_date + lag
            entry_i = None
            for i, d in enumerate(date_list):
                if d >= avail + pd.Timedelta(days=lag):
                    entry_i = i
                    break
            if entry_i is None:
                continue
            exit_i = min(entry_i + hold, len(date_list) - 1)

            entry_date = date_list[entry_i]
            exit_date = date_list[exit_i]
            self.trades.append(EventTrade(
                symbol=ev.symbol, event_type=ev.event_type,
                available_date=ev.available_date,
                entry_date=str(entry_date.date()),
                exit_date=str(exit_date.date()),
                strength=float(abs(ev.strength)),
                direction=int(ev.direction),
            ))
            for i in range(entry_i, exit_i):
                # cooldown: skip the last N bars before exit (no new entry noise)
                if cooldown and i >= exit_i - cooldown:
                    continue
                active[date_list[i]].append(
                    (ev.symbol, float(abs(ev.strength)), int(ev.direction),
                     ev.available_date, str(entry_date.date()))
                )
        return active

    def _weights_for_day(
        self, candidates: list[tuple[str, float, int, str | None, str]]
    ) -> dict[str, float]:
        if not candidates:
            return {}
        # rank by strength desc, then symbol for determinism
        ranked = sorted(candidates, key=lambda x: (-x[1], x[0]))
        chosen: dict[str, float] = {}
        for sym, _strength, _dir, _av, _ent in ranked:
            if sym in chosen:
                continue
            chosen[sym] = 0.0
            if len(chosen) >= self.config.max_positions:
                break
        n = len(chosen)
        if n == 0:
            return {}
        if self.config.weight_per_event is not None:
            w = float(self.config.weight_per_event)
        else:
            w = 1.0 / n
        return dict.fromkeys(chosen, w)

    # -- main entry ----------------------------------------------------------

    def generate_targets(
        self,
        universe: list[str],
        prices: pd.DataFrame,
        calendar: EventCalendar,
        *,
        as_of: str | None = None,
    ) -> dict[str, list[int]]:
        """Generate per-bar target quantities for the event-driven strategy."""
        if not universe:
            raise ConfigurationError("universe must be non-empty")
        missing = [s for s in universe if s not in prices.columns]
        if missing:
            raise ConfigurationError(f"prices missing symbols: {missing}")

        px = prices.loc[:, universe]
        if as_of is not None:
            px = px[px.index <= pd.Timestamp(as_of)]
        if px.empty:
            raise ConfigurationError("prices empty after as_of filter")

        dates = px.index
        active = self._active_windows(calendar, dates, set(universe))

        per_bar: dict[str, list[int]] = {sid: [] for sid in universe}
        for d in dates:
            weights = self._weights_for_day(active.get(d, []))
            if not weights:
                for sid in universe:
                    per_bar[sid].append(0)
                continue

            price_row = px.loc[d]
            price_map: dict[str, float] = {}
            for sid in universe:
                v = price_row.get(sid)
                price_map[sid] = float(v) if v is not None and not pd.isna(v) else np.nan

            full_weights = {sid: float(weights.get(sid, 0.0)) for sid in universe}
            # Only size symbols that have a valid price this bar.
            valid = [s for s in universe if not np.isnan(price_map[s]) and price_map[s] > 0]
            if not valid:
                for sid in universe:
                    per_bar[sid].append(0)
                continue
            # Renormalize weights onto valid symbols.
            total_w = sum(full_weights[s] for s in valid)
            if total_w <= 0:
                for sid in universe:
                    per_bar[sid].append(0)
                continue
            norm_weights = {s: full_weights[s] / total_w for s in valid}
            sizing_prices = {s: price_map[s] for s in valid}
            qty = build_targets(norm_weights, sizing_prices, self.config.cash,
                                lot_size=self.config.lot_size)
            for sid in universe:
                per_bar[sid].append(int(qty.get(sid, 0)) if sid in valid else 0)

        return per_bar

    def build_strategy_config(
        self,
        universe: list[str],
        prices: pd.DataFrame,
        calendar: EventCalendar,
        *,
        as_of: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Convenience wrapper returning ``strategy_config`` for PortfolioEngine."""
        targets = self.generate_targets(universe, prices, calendar, as_of=as_of)
        cfg: dict[str, Any] = {"targets": targets, "cash": self.config.cash}
        cfg.update(extra)
        return cfg


def create_event_driven_strategy(
    event_types: list[str] | None = None,
    *,
    holding_days: int = 20,
    entry_lag_days: int = 0,
    min_strength: float = 0.0,
    max_positions: int = 10,
    weight_per_event: float | None = None,
    cash: float = 1_000_000.0,
    lot_size: int = 100,
    **kwargs: Any,
) -> EventDrivenStrategy:
    """Factory for :class:`EventDrivenStrategy`."""
    config = EventDrivenConfig(
        event_types=event_types or [],
        holding_days=holding_days,
        entry_lag_days=entry_lag_days,
        min_strength=min_strength,
        max_positions=max_positions,
        weight_per_event=weight_per_event,
        cash=cash,
        lot_size=lot_size,
        **kwargs,
    )
    return EventDrivenStrategy(config)


__all__ = ["EventDrivenConfig", "EventDrivenStrategy", "EventTrade",
           "create_event_driven_strategy"]
