"""Tests for the PIT-safe fundamental data layer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.data.fundamental import (
    FundamentalProviderAdapter,
    FundamentalRecord,
    FundamentalStore,
    build_factor_panel,
)
from quant.exceptions import ConfigurationError


def _store() -> FundamentalStore:
    return FundamentalStore([
        FundamentalRecord("S00", "2022-12-31", "2023-03-31",
                          {"earnings_ps": 1.0, "book_ps": 10.0, "roe": 0.10}),
        FundamentalRecord("S00", "2023-03-31", "2023-06-30",
                          {"earnings_ps": 1.5, "book_ps": 11.0, "roe": 0.15}),
        FundamentalRecord("S00", "2023-06-30", "2023-09-30",
                          {"earnings_ps": 2.0, "book_ps": 12.0, "roe": 0.20}),
        FundamentalRecord("S01", "2022-12-31", "2023-03-31",
                          {"earnings_ps": 0.5, "book_ps": 5.0, "roe": 0.05}),
        FundamentalRecord("S01", "2023-06-30", "2023-09-30",
                          {"earnings_ps": 1.2, "book_ps": 6.0, "roe": 0.12}),
    ])


def test_latest_for_respects_announce_date() -> None:
    store = _store()
    # Before any announcement -> None
    assert store.latest_for("S00", "2023-01-01") is None
    # After first announcement, before second
    rec = store.latest_for("S00", "2023-04-15")
    assert rec is not None and rec.data["earnings_ps"] == 1.0
    # After second announcement
    rec = store.latest_for("S00", "2023-07-01")
    assert rec.data["earnings_ps"] == 1.5
    # At exact announce date inclusive
    rec = store.latest_for("S00", "2023-09-30")
    assert rec.data["earnings_ps"] == 2.0


def test_as_of_no_lookahead() -> None:
    store = _store()
    snap = store.as_of("2023-05-01", ["S00", "S01"])
    assert snap["S00"]["earnings_ps"] == 1.0
    assert snap["S01"]["earnings_ps"] == 0.5
    # Too early -> empty
    assert store.as_of("2023-01-01") == {}


def test_to_wide_pit_forward_fill() -> None:
    store = _store()
    index = pd.date_range("2023-01-01", "2023-12-31", freq="B")
    wide = store.to_wide("earnings_ps", index, ["S00", "S01"])
    # Before 2023-03-31 -> NaN
    assert np.isnan(wide.loc["2023-01-05", "S00"])
    # Between 2023-03-31 and 2023-06-30 -> 1.0
    assert wide.loc["2023-05-01", "S00"] == 1.0
    # Between 2023-06-30 and 2023-09-30 -> 1.5
    assert wide.loc["2023-08-01", "S00"] == 1.5
    # After 2023-09-30 -> 2.0
    assert wide.loc["2023-11-01", "S00"] == 2.0


def test_to_wide_no_future_leak_at_boundary() -> None:
    """A value published on day X must not appear on day X-1."""
    store = _store()
    index = pd.date_range("2023-06-29", "2023-07-03", freq="B")
    wide = store.to_wide("earnings_ps", index, ["S00"])
    before = wide.loc[pd.Timestamp("2023-06-29"), "S00"]
    on_day = wide.loc[pd.Timestamp("2023-06-30"), "S00"]
    assert before == 1.0
    assert on_day == 1.5


def test_to_panel_multiple_fields() -> None:
    store = _store()
    index = pd.date_range("2023-01-01", "2023-12-31", freq="B")
    panel = store.to_panel(["earnings_ps", "roe"], index, ["S00", "S01"])
    assert set(panel) == {"earnings_ps", "roe"}
    assert panel["roe"].loc["2023-11-01", "S00"] == 0.20


def test_build_factor_panel_merges() -> None:
    store = _store()
    index = pd.date_range("2023-01-01", "2023-12-31", freq="B")
    close = pd.DataFrame(100.0, index=index, columns=["S00", "S01"])
    price_panel = {"close": close}
    merged = build_factor_panel(price_panel, store, fields=["earnings_ps"])
    assert "earnings_ps" in merged
    assert merged["earnings_ps"].shape == close.shape
    # Original price panel must not be mutated
    assert "earnings_ps" not in price_panel


def test_build_factor_panel_requires_close() -> None:
    store = _store()
    with pytest.raises(ConfigurationError):
        build_factor_panel({"open": pd.DataFrame()}, store)


def test_record_rejects_empty_symbol() -> None:
    with pytest.raises(ConfigurationError):
        FundamentalRecord("", "2023-01-01", "2023-03-31", {})


def test_provider_adapter_lag() -> None:
    class _FakeFD:
        def __init__(self, data):
            self.data = data

    class _FakeProvider:
        def get_fundamentals(self, symbols, fields, report_date):
            return {s: _FakeFD({"earnings_ps": 1.0}) for s in symbols}

    adapter = FundamentalProviderAdapter(_FakeProvider(), announce_lag_days=90)
    store = adapter.fetch(["S00"], ["earnings_ps"], ["2023-12-31"])
    # 2023-12-31 + 90 days = 2024-03-30; available from that day onward.
    assert store.latest_for("S00", "2024-03-29") is None
    rec = store.latest_for("S00", "2024-03-30")
    assert rec is not None and rec.data["earnings_ps"] == 1.0
