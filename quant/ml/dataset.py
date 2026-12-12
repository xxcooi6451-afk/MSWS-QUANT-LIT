"""Dataset construction and purged walk-forward windows.

Labels are forward returns; training at decision date ``d`` may only use samples
whose label is fully realized and separated by a purge/embargo gap. This avoids
the classic ML leakage where a training row's label overlaps the test window.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError


def make_labels(
    close: pd.DataFrame,
    horizon: int = 5,
    mode: Literal["regression", "classification"] = "regression",
) -> pd.Series:
    """Forward-return labels indexed by ``(date, symbol)``.

    Args:
        close: wide close-price table (index=date, columns=symbol).
        horizon: forward horizon in bars.
        mode: ``"regression"`` (raw forward return) or ``"classification"``
            (1 if forward return > 0 else 0).
    """
    if horizon <= 0:
        raise ConfigurationError("horizon must be > 0")
    fwd = close.shift(-horizon) / close - 1.0
    # Flatten manually: pandas 3.0 stack() no longer preserves NaN rows.
    values = fwd.to_numpy(dtype=float).ravel()
    mi = pd.MultiIndex.from_product(
        [fwd.index, fwd.columns], names=["date", "symbol"]
    )
    long = pd.Series(values, index=mi)
    long.index.names = ["date", "symbol"]
    if mode == "classification":
        missing = long.isna()
        long = (long > 0).astype("float")
        long.loc[missing] = np.nan
    elif mode != "regression":
        raise ConfigurationError(f"unsupported label mode: {mode!r}")
    return long


def build_dataset(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    dropna: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.MultiIndex]:
    """Align features and labels into ``(X, y, index)`` arrays."""
    joined = features.join(labels.rename("__y__"), how="inner")
    if dropna:
        joined = joined.dropna(how="any")
    if joined.empty:
        raise ConfigurationError("empty dataset after aligning features and labels")
    y = joined.pop("__y__").to_numpy(dtype=float)
    X = joined.to_numpy(dtype=float)
    return X, y, joined.index


def purged_train_index(
    index: pd.MultiIndex,
    dates: pd.DatetimeIndex,
    as_of: str | pd.Timestamp,
    *,
    train_window_bars: int,
    horizon_bars: int,
    purge_bars: int,
) -> pd.MultiIndex:
    """Select training rows whose labels are fully realized before ``as_of``.

    Window (in bar counts): ``[pos - train_window_bars, pos - purge_bars - horizon_bars]``
    where ``pos`` is the position of ``as_of`` in ``dates``.
    """
    as_of_ts = pd.Timestamp(as_of)
    pos = int(dates.searchsorted(as_of_ts, side="right")) - 1
    if pos < 0:
        return index[:0]
    hi = pos - int(purge_bars) - int(horizon_bars)
    lo = max(0, pos - int(train_window_bars))
    if hi < lo:
        return index[:0]
    allowed = set(dates[lo:hi + 1])
    row_dates = index.get_level_values("date")
    mask = np.array([d in allowed for d in row_dates])
    return index[mask]


def temporal_split(
    index: pd.MultiIndex,
    dates: pd.DatetimeIndex,
    as_of: str | pd.Timestamp,
    *,
    horizon_bars: int,
    purge_bars: int,
) -> tuple[pd.MultiIndex, pd.MultiIndex]:
    """Split rows into (train-eligible, predict-today) by PIT rules.

    Train-eligible = labels fully realized before ``as_of`` (minus purge).
    Predict-today = rows dated exactly ``as_of``.
    """
    as_of_ts = pd.Timestamp(as_of)
    pos = int(dates.searchsorted(as_of_ts, side="right")) - 1
    if pos < 0:
        return index[:0], index[:0]
    hi = pos - int(purge_bars) - int(horizon_bars)
    allowed = set(dates[: hi + 1]) if hi >= 0 else set()
    row_dates = index.get_level_values("date")
    train_mask = np.array([d in allowed for d in row_dates])
    pred_mask = np.array([d == as_of_ts for d in row_dates])
    return index[train_mask], index[pred_mask]


__all__ = ["make_labels", "build_dataset", "purged_train_index", "temporal_split"]
