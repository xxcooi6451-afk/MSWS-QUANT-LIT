"""Tests for limit-up/limit-down counting (pure, zero-network)."""
from __future__ import annotations

import pandas as pd

from quant.sector.limit_stats import (
    at_limit_masks,
    concept_limit_stats,
    daily_limit_counts,
    latest_limit_snapshot,
    limit_pcts_for_symbols,
    limit_up_streaks,
)


def _panel():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    close = pd.DataFrame(
        {
            "600000": [10.0, 10.0, 11.0, 12.1],   # main board, +10% on day2 & day3
            "300750": [10.0, 10.0, 11.0, 12.1],   # ChiNext 20%: +10% is NOT a limit
            "600001": [10.0, 10.0, 10.0, 9.0],    # -10% on day3 -> limit-down
            "688981": [10.0, 10.0, 11.0, 13.2],   # STAR 20%: +20% on day3 -> limit-up
        },
        index=dates,
    )
    return dates, close


def test_limit_width_by_board():
    pcts = limit_pcts_for_symbols(["600000", "300750", "688981", "830799"])
    assert pcts["600000"] == 0.10
    assert pcts["300750"] == 0.20
    assert pcts["688981"] == 0.20
    assert pcts["830799"] == 0.30


def test_st_symbol_uses_five_percent():
    pcts = limit_pcts_for_symbols(["600000"], st_symbols=["600000"])
    assert pcts["600000"] == 0.05


def test_at_limit_masks_respects_board_width():
    _, close = _panel()
    up, down = at_limit_masks(close)
    day = close.index[3]
    # +10% main board is a limit; +10% ChiNext is not; +20% STAR is a limit.
    assert bool(up.loc[day, "600000"]) is True
    assert bool(up.loc[day, "300750"]) is False
    assert bool(up.loc[day, "688981"]) is True
    assert bool(down.loc[day, "600001"]) is True


def test_first_row_has_no_limits_without_prev_close():
    _, close = _panel()
    up, down = at_limit_masks(close)
    assert not up.iloc[0].any()
    assert not down.iloc[0].any()


def test_daily_limit_counts():
    _, close = _panel()
    counts = daily_limit_counts(close)
    assert list(counts.columns) == ["limit_up", "limit_down"]
    assert counts.loc[close.index[1], "limit_up"] == 0
    assert counts.loc[close.index[2], "limit_up"] == 1     # 600000
    assert counts.loc[close.index[3], "limit_up"] == 2     # 600000 + 688981
    assert counts.loc[close.index[3], "limit_down"] == 1   # 600001


def test_limit_up_streaks_counts_trailing_run():
    idx = pd.date_range("2025-01-01", periods=4, freq="D")
    mask = pd.DataFrame(
        {"A": [True, True, True, True], "B": [False, True, False, False]},
        index=idx,
    )
    streaks = limit_up_streaks(mask)
    assert streaks["A"] == 4     # trailing run to the end
    assert streaks["B"] == 0     # last bar not a limit-up


def test_latest_limit_snapshot():
    _, close = _panel()
    snap = latest_limit_snapshot(close)
    assert snap.limit_up_count == 2
    assert set(snap.limit_up_symbols) == {"600000", "688981"}
    assert snap.limit_down_symbols == ["600001"]
    assert snap.max_streak == 2          # 600000 limit-up on day2 + day3
    assert snap.trading_date == str(close.index[-1].date())


def test_concept_limit_stats_aggregates_members():
    _, close = _panel()
    up, down = at_limit_masks(close)
    stats = concept_limit_stats(
        {"AI": ["600000", "688981"], "BANK": ["600001"]}, up, down,
    )
    assert stats["AI"]["limit_up_count"] == 2
    assert stats["AI"]["max_streak"] == 2
    assert stats["BANK"]["limit_up_count"] == 0
    assert stats["BANK"]["limit_down_count"] == 1


def test_empty_close_returns_empty():
    empty = pd.DataFrame()
    up, down = at_limit_masks(empty)
    assert up.empty and down.empty
    assert daily_limit_counts(empty).empty
    assert limit_up_streaks(empty).empty


def test_custom_tolerance_widens_limit_detection():
    """A close slightly below the exact limit still counts within tolerance."""
    _, close = _panel()
    strict_up, _ = at_limit_masks(close, tolerance=0.0)
    loose_up, _ = at_limit_masks(close, tolerance=0.02)
    day = close.index[2]
    assert bool(strict_up.loc[day, "600000"]) is True    # exactly +10%
    assert loose_up.loc[day].sum() >= strict_up.loc[day].sum()


def test_limit_pct_override_wins_over_board_rule():
    _, close = _panel()
    up, _ = at_limit_masks(close, limit_pcts={"300750": 0.10})
    day = close.index[2]
    assert bool(up.loc[day, "300750"]) is True   # forced to 10% width
