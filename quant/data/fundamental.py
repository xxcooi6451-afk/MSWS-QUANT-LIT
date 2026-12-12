"""Point-in-Time (PIT) safe fundamental data layer.

Financial statements are only knowable *after* they are announced, so a factor
computed at date ``d`` must not see a report whose ``announce_date`` is later
than ``d``. This module models that constraint explicitly.

Key objects:
  - :class:`FundamentalRecord` — one reported period for one symbol, with the
    publication (announce) date.
  - :class:`FundamentalStore`  — an indexed, PIT-safe collection of records.
    ``as_of(date)`` and ``to_panel(...)`` never leak future information.
  - :func:`build_factor_panel` — merges fundamental wide tables into an existing
    factor panel so ``basic_library`` factors such as ``ep``/``roe`` can compute.

The store is provider-agnostic; :class:`FundamentalProviderAdapter` adapts the
``DataProvider.get_fundamentals`` interface used elsewhere in ``quant.data``.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError


@dataclass(frozen=True)
class FundamentalRecord:
    """One financial report period for one symbol, PIT-tagged.

    Attributes:
        symbol: instrument identifier.
        period: reporting period end (e.g. "2023-12-31"); informational.
        announce_date: the date the report became publicly available. This is
            the *only* date the PIT filter uses.
        data: field name -> value (e.g. ``{"earnings_ps": 1.23, "roe": 0.18}``).
    """

    symbol: str
    period: str
    announce_date: str
    data: dict[str, float]

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ConfigurationError("FundamentalRecord.symbol must be non-empty")
        ts = pd.Timestamp(self.announce_date)
        if pd.isna(ts):
            raise ConfigurationError(
                f"FundamentalRecord.announce_date invalid: {self.announce_date!r}"
            )
        object.__setattr__(self, "announce_date", ts.strftime("%Y-%m-%d"))
        clean: dict[str, float] = {}
        for k, v in self.data.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            clean[str(k)] = fv
        object.__setattr__(self, "data", clean)


class FundamentalStore:
    """PIT-safe collection of :class:`FundamentalRecord`."""

    def __init__(self, records: Iterable[FundamentalRecord] | None = None):
        self._by_symbol: dict[str, list[FundamentalRecord]] = {}
        self._fields: set[str] = set()
        if records:
            for rec in records:
                self.add(rec)
        self._sort()

    # -- construction --------------------------------------------------------

    def add(self, record: FundamentalRecord) -> None:
        self._by_symbol.setdefault(record.symbol, []).append(record)
        self._fields.update(record.data.keys())

    def extend(self, records: Iterable[FundamentalRecord]) -> None:
        for rec in records:
            self.add(rec)
        self._sort()

    def _sort(self) -> None:
        for sym in self._by_symbol:
            self._by_symbol[sym].sort(key=lambda r: r.announce_date)

    # -- introspection -------------------------------------------------------

    @property
    def symbols(self) -> list[str]:
        return sorted(self._by_symbol)

    @property
    def fields(self) -> list[str]:
        return sorted(self._fields)

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_symbol.values())

    # -- PIT queries ---------------------------------------------------------

    def latest_for(self, symbol: str, as_of: str | pd.Timestamp) -> FundamentalRecord | None:
        """Latest record whose announce_date <= as_of (None if none available)."""
        cutoff = pd.Timestamp(as_of).strftime("%Y-%m-%d")
        recs = self._by_symbol.get(symbol)
        if not recs:
            return None
        best: FundamentalRecord | None = None
        for rec in recs:  # sorted ascending by announce_date
            if rec.announce_date <= cutoff:
                best = rec
            else:
                break
        return best

    def as_of(self, as_of: str | pd.Timestamp,
              symbols: list[str] | None = None) -> dict[str, dict[str, float]]:
        """Return ``{symbol: {field: value}}`` using only data known by as_of."""
        syms = symbols if symbols is not None else self.symbols
        out: dict[str, dict[str, float]] = {}
        for sym in syms:
            rec = self.latest_for(sym, as_of)
            if rec is not None:
                out[sym] = dict(rec.data)
        return out

    def to_wide(self, field_name: str, index: pd.DatetimeIndex,
                symbols: list[str]) -> pd.DataFrame:
        """Build a wide table for one field, PIT-aligned to ``index``.

        For each date the value is the most recent report announced on/before
        that date, forward-filled until the next announcement.
        """
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            recs = self._by_symbol.get(sym, [])
            if not recs:
                cols[sym] = pd.Series(np.nan, index=index)
                continue
            # Build a sparse series keyed by announce_date for this field.
            ann = [r.announce_date for r in recs]
            vals = [r.data.get(field_name, np.nan) for r in recs]
            s = pd.Series(vals, index=pd.to_datetime(ann)).sort_index()
            s = s[~s.index.duplicated(keep="last")]
            # Reindex onto the target calendar with forward-fill (PIT).
            aligned = s.reindex(
                s.index.union(index)
            ).ffill().reindex(index)
            cols[sym] = aligned
        return pd.DataFrame(cols, index=index)

    def to_panel(self, field_names: list[str], index: pd.DatetimeIndex,
                 symbols: list[str]) -> dict[str, pd.DataFrame]:
        """Build ``{field: wide_table}`` for all requested fields."""
        return {f: self.to_wide(f, index, symbols) for f in field_names}


# ---------------------------------------------------------------------------
# Provider adapter
# ---------------------------------------------------------------------------

class FundamentalProviderAdapter:
    """Adapts ``DataProvider.get_fundamentals`` into a :class:`FundamentalStore`.

    Financial reports are published with a lag; callers pass the mapping between
    reporting period and publication date (or a fixed lag in days).
    """

    def __init__(self, provider: Any, *, announce_lag_days: int = 90):
        self.provider = provider
        self.announce_lag_days = int(announce_lag_days)

    def fetch(
        self,
        symbols: list[str],
        fields: list[str],
        periods: list[str],
        *,
        announce_dates: dict[str, str] | None = None,
    ) -> FundamentalStore:
        """Fetch fundamentals for multiple periods and build a PIT store.

        Args:
            symbols: instrument list.
            fields: field names to retrieve.
            periods: reporting periods (e.g. ["2023-12-31", "2024-03-31"]).
            announce_dates: optional ``{period: announce_date}`` override. When
                absent, ``announce_date = period + announce_lag_days``.
        """
        store = FundamentalStore()
        for period in periods:
            report = self.provider.get_fundamentals(symbols, fields, period)
            for sym, fd in (report or {}).items():
                data = fd.data if hasattr(fd, "data") else dict(fd)
                ann = None
                if announce_dates and period in announce_dates:
                    ann = announce_dates[period]
                else:
                    ann = (pd.Timestamp(period)
                           + pd.Timedelta(days=self.announce_lag_days)).strftime("%Y-%m-%d")
                store.add(FundamentalRecord(
                    symbol=sym, period=str(period), announce_date=ann, data=data,
                ))
        return store


# ---------------------------------------------------------------------------
# Merge helper
# ---------------------------------------------------------------------------

def build_factor_panel(
    price_panel: dict[str, pd.DataFrame],
    store: FundamentalStore,
    *,
    fields: list[str] | None = None,
    symbols: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, pd.DataFrame]:
    """Merge PIT-aligned fundamental wide tables into a price/factor panel.

    The resulting panel can be passed straight to ``compute_library_factor`` so
    factors like ``ep``/``roe``/``sales_ps`` resolve their required columns.

    Args:
        price_panel: existing panel; its ``close`` table defines the calendar.
        store: PIT fundamental store.
        fields: fields to merge; defaults to every field in the store.
        symbols: symbol universe; defaults to ``close`` columns.
        overwrite: if False, existing panel columns are preserved.
    """
    if "close" not in price_panel:
        raise ConfigurationError("price_panel must contain a 'close' table")
    close = price_panel["close"]
    index = close.index
    syms = symbols if symbols is not None else list(close.columns)
    use_fields = fields if fields is not None else store.fields

    merged = dict(price_panel)
    for f in use_fields:
        if f in merged and not overwrite:
            continue
        merged[f] = store.to_wide(f, index, syms)
    return merged


__all__ = [
    "FundamentalRecord",
    "FundamentalStore",
    "FundamentalProviderAdapter",
    "build_factor_panel",
]
