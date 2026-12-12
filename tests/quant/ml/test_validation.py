"""Date-level purged walk-forward validation contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.ml.validation import purged_walk_forward_splits


def test_splits_keep_cross_sections_together_and_enforce_label_gap():
    dates = pd.date_range("2025-01-02", periods=18, freq="B")
    row_dates = np.repeat(dates.to_numpy(), 3)
    row_dates = np.random.default_rng(7).permutation(row_dates)
    horizon = 2
    purge = 1

    folds = purged_walk_forward_splits(
        row_dates, n_splits=3, horizon_bars=horizon, purge_bars=purge,
    )

    assert len(folds) == 3
    validated_dates = []
    for train, test in folds:
        train_dates = pd.DatetimeIndex(row_dates[train])
        test_dates = pd.DatetimeIndex(row_dates[test])
        assert not set(train).intersection(test)
        assert not set(train_dates).intersection(test_dates)
        assert train_dates.max() < test_dates.min()

        train_end = dates.get_loc(train_dates.max())
        test_start = dates.get_loc(test_dates.min())
        assert train_end + horizon + purge < test_start
        for date in test_dates.unique():
            assert np.sum(row_dates == date) == np.sum(test_dates == date)
        validated_dates.extend(test_dates.unique())

    assert len(validated_dates) == len(set(validated_dates))


def test_split_fold_dates_do_not_depend_on_input_row_order():
    dates = pd.date_range("2025-01-02", periods=12, freq="B")
    row_dates = np.repeat(dates.to_numpy(), 2)

    original = purged_walk_forward_splits(row_dates, n_splits=2)
    shuffled_dates = np.random.default_rng(11).permutation(row_dates)
    shuffled = purged_walk_forward_splits(shuffled_dates, n_splits=2)

    for (train_a, test_a), (train_b, test_b) in zip(original, shuffled, strict=True):
        assert set(row_dates[train_a]) == set(shuffled_dates[train_b])
        assert set(row_dates[test_a]) == set(shuffled_dates[test_b])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_splits": 1},
        {"n_splits": 2, "horizon_bars": 0},
        {"n_splits": 2, "purge_bars": -1},
    ],
)
def test_split_rejects_invalid_window_parameters(kwargs):
    dates = pd.date_range("2025-01-02", periods=12, freq="B")

    with pytest.raises(ValueError):
        purged_walk_forward_splits(dates, **kwargs)


def test_split_rejects_missing_dates_and_insufficient_history():
    dates = pd.date_range(
        "2025-01-02", periods=5, freq="B",
    ).to_numpy(dtype=object)
    dates[1] = None
    with pytest.raises(ValueError, match="missing"):
        purged_walk_forward_splits(dates)

    with pytest.raises(ValueError, match="valid folds"):
        purged_walk_forward_splits(
            pd.date_range("2025-01-02", periods=4, freq="B"),
            n_splits=3,
            horizon_bars=2,
        )
