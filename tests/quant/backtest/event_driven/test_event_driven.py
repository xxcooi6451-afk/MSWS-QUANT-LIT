"""Tests for the event-driven strategy framework."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest.strategies.event_driven import (
    Event,
    EventCalendar,
    create_event_driven_strategy,
    detect_dividend_events,
    detect_earnings_events,
    detect_index_rebalance_events,
)
from quant.exceptions import ConfigurationError


def _prices(n_days: int = 120, n_symbols: int = 6, seed: int = 11):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    syms = [f"S{i:02d}" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 + rng.normal(0, 1, (n_days, n_symbols)).cumsum(axis=0),
        index=dates, columns=syms,
    ).abs() + 10
    return syms, close


# -- Event model -------------------------------------------------------------

def test_event_available_after_event_date_rejected() -> None:
    with pytest.raises(ConfigurationError):
        Event("S00", "earnings", "2023-03-01", "2023-04-01")


def test_event_defaults_available_to_event_date() -> None:
    ev = Event("S00", "earnings", "2023-03-01")
    assert ev.available_date == "2023-03-01"


def test_calendar_available_on_is_pit_safe() -> None:
    cal = EventCalendar([
        Event("S00", "earnings", "2023-03-01"),
        Event("S01", "earnings", "2023-05-01"),
    ])
    assert len(cal.available_on("2023-04-01")) == 1
    assert len(cal.available_on("2023-06-01")) == 2
    assert len(cal.available_on("2023-01-01")) == 0


def test_calendar_filters() -> None:
    cal = EventCalendar([
        Event("S00", "earnings", "2023-03-01"),
        Event("S01", "dividend", "2023-03-15"),
        Event("S00", "dividend", "2023-04-01"),
    ])
    assert len(cal.available_on("2023-04-02", event_types=["dividend"])) == 2
    assert len(cal.available_on("2023-04-02", symbols=["S00"])) == 2


# -- Detectors ---------------------------------------------------------------

def test_detect_earnings_events() -> None:
    df = pd.DataFrame({
        "symbol": ["S00", "S01", "S02"],
        "announce_date": ["2023-03-01", "2023-03-02", "2023-03-03"],
        "event_date": ["2023-03-01", "2023-03-02", "2023-03-03"],
        "eps_actual": [1.2, 0.8, 1.0],
        "eps_estimate": [1.0, 1.0, 1.0],
    })
    events = detect_earnings_events(df)
    assert len(events) == 3
    assert events[0].direction == 1        # positive surprise
    assert events[1].direction == -1       # negative surprise
    assert events[2].strength == 0.0       # no surprise


def test_detect_earnings_skips_missing() -> None:
    df = pd.DataFrame({
        "symbol": ["S00"],
        "announce_date": ["2023-03-01"],
        "eps_actual": [np.nan],
        "eps_estimate": [1.0],
    })
    assert detect_earnings_events(df) == []


def test_detect_dividend_events() -> None:
    df = pd.DataFrame({
        "symbol": ["S00", "S01"],
        "announce_date": ["2023-04-01", "2023-04-02"],
        "ex_date": ["2023-04-15", "2023-04-16"],
        "dividend_amount": [0.5, 0.2],
        "prev_dividend": [0.4, 0.3],
    })
    events = detect_dividend_events(df)
    assert len(events) == 2
    assert events[0].direction == 1        # dividend raised
    assert events[1].direction == -1       # dividend cut


def test_detect_index_rebalance_events() -> None:
    df = pd.DataFrame({
        "symbol": ["S00", "S01"],
        "announce_date": ["2023-05-01", "2023-05-01"],
        "effective_date": ["2023-06-01", "2023-06-01"],
        "action": ["add", "remove"],
    })
    events = detect_index_rebalance_events(df)
    assert len(events) == 2
    assert events[0].direction == 1
    assert events[1].direction == -1


def test_detector_missing_columns_raises() -> None:
    with pytest.raises(ConfigurationError):
        detect_earnings_events(pd.DataFrame({"symbol": ["S00"]}))


# -- Strategy ----------------------------------------------------------------

def test_event_strategy_targets_alignment() -> None:
    syms, prices = _prices()
    cal = EventCalendar([
        Event("S00", "earnings", "2023-02-01", strength=0.3),
        Event("S01", "earnings", "2023-03-01", strength=0.2),
    ])
    strat = create_event_driven_strategy(
        event_types=["earnings"], holding_days=10, max_positions=5
    )
    targets = strat.generate_targets(syms, prices, cal)
    assert set(targets) == set(syms)
    for sid in syms:
        assert len(targets[sid]) == len(prices.index)
        assert all(q >= 0 and q % 100 == 0 for q in targets[sid])


def test_event_strategy_holds_for_holding_days() -> None:
    syms, prices = _prices()
    cal = EventCalendar([Event("S00", "earnings", "2023-02-01", strength=1.0)])
    strat = create_event_driven_strategy(
        event_types=["earnings"], holding_days=5, max_positions=1, cash=1_000_000
    )
    targets = strat.generate_targets(syms, prices, cal)
    held = [i for i, q in enumerate(targets["S00"]) if q > 0]
    assert held, "expected a non-empty holding window"
    assert len(held) == 5, f"expected 5 held bars, got {len(held)}"
    # Held bars must be contiguous
    assert held == list(range(held[0], held[0] + 5))


def test_event_strategy_min_strength_filter() -> None:
    syms, prices = _prices()
    cal = EventCalendar([
        Event("S00", "earnings", "2023-02-01", strength=0.01),
        Event("S01", "earnings", "2023-02-02", strength=0.50),
    ])
    strat = create_event_driven_strategy(
        event_types=["earnings"], holding_days=5, min_strength=0.1, max_positions=5
    )
    targets = strat.generate_targets(syms, prices, cal)
    assert sum(targets["S00"]) == 0      # filtered out (too weak)
    assert sum(targets["S01"]) > 0       # kept


def test_event_strategy_max_positions_cap() -> None:
    syms, prices = _prices(n_symbols=6)
    cal = EventCalendar([
        Event(f"S{i:02d}", "earnings", "2023-02-01", strength=1.0 - i * 0.01)
        for i in range(6)
    ])
    strat = create_event_driven_strategy(
        event_types=["earnings"], holding_days=5, max_positions=2
    )
    targets = strat.generate_targets(syms, prices, cal)
    # At most 2 symbols may hold at any bar
    n_active = [sum(1 for s in syms if targets[s][i] > 0) for i in range(len(prices.index))]
    assert max(n_active) <= 2
    assert max(n_active) == 2


def test_event_strategy_no_lookahead() -> None:
    """Appending future events must not change historical targets."""
    syms, prices = _prices(n_days=100)
    early = EventCalendar([Event("S00", "earnings", "2023-02-01", strength=1.0)])
    strat = create_event_driven_strategy(event_types=["earnings"], holding_days=5, max_positions=3)
    targets_early = strat.generate_targets(syms, prices, early)

    # Add a future event that occurs after the truncated window.
    full = EventCalendar([
        Event("S00", "earnings", "2023-02-01", strength=1.0),
        Event("S01", "earnings", "2023-12-01", strength=1.0),
    ])
    strat2 = create_event_driven_strategy(event_types=["earnings"], holding_days=5, max_positions=3)
    targets_full = strat2.generate_targets(syms, prices, full)

    cut = 60
    for sid in syms:
        assert targets_early[sid][:cut] == targets_full[sid][:cut]


def test_event_strategy_empty_universe() -> None:
    _, prices = _prices()
    strat = create_event_driven_strategy(event_types=["earnings"])
    with pytest.raises(ConfigurationError):
        strat.generate_targets([], prices, EventCalendar())


def test_build_strategy_config() -> None:
    syms, prices = _prices()
    cal = EventCalendar([Event("S00", "earnings", "2023-02-01")])
    strat = create_event_driven_strategy(event_types=["earnings"], holding_days=5)
    cfg = strat.build_strategy_config(syms, prices, cal, max_position_pct=0.5)
    assert set(cfg.keys()) >= {"targets", "cash"}
    assert cfg["max_position_pct"] == 0.5
