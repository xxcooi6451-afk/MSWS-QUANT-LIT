"""Event detectors.

Convert raw event data (``pandas.DataFrame``) into PIT-tagged :class:`Event`
objects. Each detector is pure: it never fetches, never fills, and raises
``ConfigurationError`` on missing required columns.

Expected schemas (column names are configurable via ``cols=``):
  earnings:  symbol, announce_date, [event_date], eps_actual, eps_estimate
  dividend:  symbol, announce_date, ex_date, dividend_amount, [prev_dividend]
  rebalance: symbol, announce_date, effective_date, action  ("add" | "remove")
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError

from .events import Event, EventType


def _require_cols(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ConfigurationError(f"event data missing required columns: {missing}")


def _col(df: pd.DataFrame, *candidates: str) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def detect_earnings_events(
    df: pd.DataFrame,
    *,
    surprise_col: str | None = None,
    cols: dict[str, str] | None = None,
) -> list[Event]:
    """Build earnings surprise events.

    Surprise is standardized EPS surprise: ``(actual - estimate) / |estimate|``.
    Direction is the sign of surprise; strength is ``|surprise|``.
    """
    cols = cols or {}
    sym = cols.get("symbol", "symbol")
    ann = cols.get("announce_date", _col(df, "announce_date", "ann_date") or "announce_date")
    evd = cols.get("event_date", _col(df, "event_date", "report_date") or "event_date")
    _require_cols(df, [sym, ann])

    estimate_col = cols.get("eps_estimate", _col(df, "eps_estimate", "estimate") or "eps_estimate")
    if surprise_col is not None:
        _require_cols(df, [surprise_col])
    elif estimate_col in df.columns:
        actual_col = cols.get("eps_actual", _col(df, "eps_actual", "actual") or "eps_actual")
        _require_cols(df, [actual_col])

    events: list[Event] = []
    for _, row in df.iterrows():
        if surprise_col is not None:
            surprise = float(row[surprise_col])
        else:
            actual = float(row.get(actual_col, np.nan))
            est = float(row.get(estimate_col, np.nan))
            if np.isnan(actual) or np.isnan(est) or est == 0:
                continue
            surprise = (actual - est) / abs(est)
        symbol = str(row[sym])
        available = str(pd.Timestamp(row[ann]).date())
        event_date = (
            str(pd.Timestamp(row[evd]).date()) if evd in df.columns and pd.notna(row[evd])
            else available
        )
        events.append(Event(
            symbol=symbol,
            event_type=EventType.EARNINGS.value,
            event_date=event_date,
            available_date=available,
            direction=int(np.sign(surprise)),
            strength=float(abs(surprise)),
            metadata={"surprise": float(surprise)},
        ))
    return events


def detect_dividend_events(
    df: pd.DataFrame,
    *,
    cols: dict[str, str] | None = None,
) -> list[Event]:
    """Build dividend events; direction reflects dividend change."""
    cols = cols or {}
    sym = cols.get("symbol", "symbol")
    ann = cols.get("announce_date", _col(df, "announce_date", "ann_date") or "announce_date")
    ex = cols.get("ex_date", _col(df, "ex_date", "ex_date", "exdividend_date") or "ex_date")
    amt = cols.get("dividend_amount", _col(df, "dividend_amount", "cash_div") or "dividend_amount")
    _require_cols(df, [sym, ann, ex, amt])
    prev = cols.get("prev_dividend", "prev_dividend")

    events: list[Event] = []
    for _, row in df.iterrows():
        amount = float(row[amt])
        if prev in df.columns and pd.notna(row[prev]) and float(row[prev]) != 0:
            change = (amount - float(row[prev])) / abs(float(row[prev]))
            direction = int(np.sign(change))
            strength = abs(change)
        else:
            direction = 1  # any dividend is treated as a mild positive catalyst
            strength = amount
        events.append(Event(
            symbol=str(row[sym]),
            event_type=EventType.DIVIDEND.value,
            event_date=str(pd.Timestamp(row[ex]).date()),
            available_date=str(pd.Timestamp(row[ann]).date()),
            direction=direction,
            strength=float(strength),
            metadata={"dividend_amount": amount},
        ))
    return events


def detect_index_rebalance_events(
    df: pd.DataFrame,
    *,
    cols: dict[str, str] | None = None,
) -> list[Event]:
    """Build index add/remove events."""
    cols = cols or {}
    sym = cols.get("symbol", "symbol")
    ann = cols.get("announce_date", _col(df, "announce_date", "ann_date") or "announce_date")
    eff = cols.get("effective_date", _col(df, "effective_date", "eff_date") or "effective_date")
    action = cols.get("action", "action")
    _require_cols(df, [sym, ann, eff, action])

    events: list[Event] = []
    for _, row in df.iterrows():
        act = str(row[action]).strip().lower()
        if act in ("add", "inclusion", "include", "+"):
            direction = 1
        elif act in ("remove", "deletion", "delete", "-", "exclude"):
            direction = -1
        else:
            continue
        events.append(Event(
            symbol=str(row[sym]),
            event_type=EventType.INDEX_REBALANCE.value,
            event_date=str(pd.Timestamp(row[eff]).date()),
            available_date=str(pd.Timestamp(row[ann]).date()),
            direction=direction,
            strength=1.0,
            metadata={"action": act},
        ))
    return events


def events_from_frame(
    df: pd.DataFrame,
    *,
    event_type: str = EventType.CUSTOM.value,
    cols: dict[str, Any] | None = None,
) -> list[Event]:
    """Generic adapter: build events from a frame with symbol/date columns."""
    cols = cols or {}
    sym = cols.get("symbol", "symbol")
    evd = cols.get("event_date", "event_date")
    _require_cols(df, [sym, evd])
    ann = cols.get("available_date", "available_date")
    direction_col = cols.get("direction", "direction")
    strength_col = cols.get("strength", "strength")

    events: list[Event] = []
    for _, row in df.iterrows():
        available = (
            str(pd.Timestamp(row[ann]).date())
            if ann in df.columns and pd.notna(row[ann])
            else str(pd.Timestamp(row[evd]).date())
        )
        events.append(Event(
            symbol=str(row[sym]),
            event_type=str(row.get("event_type", event_type)),
            event_date=str(pd.Timestamp(row[evd]).date()),
            available_date=available,
            direction=int(row.get(direction_col, 1)) if direction_col in df.columns else 1,
            strength=float(row.get(strength_col, 1.0)) if strength_col in df.columns else 1.0,
        ))
    return events


__all__ = [
    "detect_earnings_events",
    "detect_dividend_events",
    "detect_index_rebalance_events",
    "events_from_frame",
]
