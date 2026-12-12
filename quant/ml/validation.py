"""Date-level validation windows for cross-sectional financial models."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _integer_at_least(name: str, value: int, minimum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def purged_walk_forward_splits(
    dates: Any,
    *,
    n_splits: int = 5,
    horizon_bars: int = 1,
    purge_bars: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return chronological train/validation row indices for dated samples.

    All rows from one date stay in the same partition. Training is strictly
    walk-forward: a training label must be realized before the first validation
    date, with an additional purge gap. Unlike ``TimeSeriesSplit`` on rows,
    multiple assets observed on the same date can never leak across a fold.

    Args:
        dates: One decision date per sample; input row order is irrelevant.
        n_splits: Number of validation blocks at the end of the date axis.
        horizon_bars: Forward-label realization horizon in trading bars.
        purge_bars: Additional trading-bar gap before each validation block.

    Raises:
        ValueError: If dates are missing or the requested folds cannot all be
            built with non-empty training and validation partitions.
    """
    n_splits = _integer_at_least("n_splits", n_splits, 2)
    horizon_bars = _integer_at_least("horizon_bars", horizon_bars, 1)
    purge_bars = _integer_at_least("purge_bars", purge_bars, 0)
    parsed = pd.DatetimeIndex(pd.to_datetime(dates, errors="raise"))
    if parsed.isna().any():
        raise ValueError("dates must not contain missing values")

    unique_dates = parsed.unique().sort_values()
    test_size = len(unique_dates) // (n_splits + 1)
    initial_size = len(unique_dates) - n_splits * test_size
    positions = unique_dates.get_indexer(parsed)
    folds: list[tuple[np.ndarray, np.ndarray]] = []

    for fold in range(n_splits):
        test_start = initial_size + fold * test_size
        test_end = test_start + test_size
        train_end = test_start - horizon_bars - purge_bars
        if test_size == 0 or train_end <= 0:
            continue
        train = np.flatnonzero(positions < train_end)
        test = np.flatnonzero(
            (positions >= test_start) & (positions < test_end)
        )
        if len(train) and len(test):
            folds.append((train, test))

    if len(folds) != n_splits:
        raise ValueError(
            f"Could not build {n_splits} valid folds from "
            f"{len(unique_dates)} unique dates"
        )
    return folds


__all__ = ["purged_walk_forward_splits"]
