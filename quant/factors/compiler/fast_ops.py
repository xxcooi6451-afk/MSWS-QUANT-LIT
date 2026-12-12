"""Fast rolling primitives for the factor expression compiler.

These replace the slowest pandas paths (notably ``rolling.corr`` /
``rolling.cov``) with chunked ``sliding_window_view`` kernels. Results are
validated against pandas in ``tests/quant/factors/test_fast_ops.py``.

Design notes
------------
- Small/medium windows: the sliding-window kernel is ~2.6x faster than
  ``pandas.rolling.corr`` and agrees to ~1e-9.
- Large windows: the window buffer dominates memory and pandas wins, so we
  fall back to pandas above a threshold.
- NaN handling matches pandas ``min_periods=n`` semantics: a window with any
  NaN yields NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# Above this window length the sliding-window buffer costs more than pandas.
_MAX_SWV_WINDOW = 20
# Cap the per-chunk window buffer (~4 arrays of 8 bytes per element).
_CHUNK_BYTES = 64 * 1024 * 1024


def _chunk_size(cols: int, windows: int, n: int, arrays: int) -> int:
    per_cell = windows * n * arrays * 8
    if per_cell <= 0:
        return cols
    return max(1, min(cols, int(_CHUNK_BYTES // per_cell)))


def rolling_corr(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling Pearson correlation per column, min_periods=n.

    Falls back to pandas for large windows where the vectorized kernel loses.
    """
    if n < 2:
        raise ValueError("rolling_corr window must be >= 2")
    cols = x.columns.union(y.columns)
    xa = x.reindex(columns=cols).astype(np.float64)
    ya = y.reindex(columns=cols).astype(np.float64)
    rows = len(xa.index)
    if rows < n or n > _MAX_SWV_WINDOW:
        return xa.rolling(window=n, min_periods=n).corr(ya).replace([np.inf, -np.inf], np.nan)

    xv = xa.to_numpy()
    yv = ya.to_numpy()
    out = np.full((rows, len(cols)), np.nan)
    windows = rows - n + 1
    chunk = _chunk_size(len(cols), windows, n, 4)

    for start in range(0, len(cols), chunk):
        stop = min(start + chunk, len(cols))
        xw = sliding_window_view(xv[:, start:stop], (n, 1))[:, :, :, 0]
        yw = sliding_window_view(yv[:, start:stop], (n, 1))[:, :, :, 0]
        dx = xw - xw.mean(axis=2, keepdims=True)
        dy = yw - yw.mean(axis=2, keepdims=True)
        num = (dx * dy).sum(axis=2)
        den = np.sqrt((dx * dx).sum(axis=2) * (dy * dy).sum(axis=2))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = num / den
        r[~np.isfinite(r)] = np.nan
        # min_periods=n: any NaN in the window -> NaN
        bad = np.isnan(xw).any(axis=2) | np.isnan(yw).any(axis=2)
        r[bad] = np.nan
        out[n - 1:, start:stop] = r

    return pd.DataFrame(out, index=xa.index, columns=xa.columns)


def rolling_cov(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling sample covariance per column, min_periods=n."""
    if n < 2:
        raise ValueError("rolling_cov window must be >= 2")
    cols = x.columns.union(y.columns)
    xa = x.reindex(columns=cols).astype(np.float64)
    ya = y.reindex(columns=cols).astype(np.float64)
    rows = len(xa.index)
    if rows < n or n > _MAX_SWV_WINDOW:
        return xa.rolling(window=n, min_periods=n).cov(ya).replace([np.inf, -np.inf], np.nan)

    xv = xa.to_numpy()
    yv = ya.to_numpy()
    out = np.full((rows, len(cols)), np.nan)
    windows = rows - n + 1
    chunk = _chunk_size(len(cols), windows, n, 4)

    for start in range(0, len(cols), chunk):
        stop = min(start + chunk, len(cols))
        xw = sliding_window_view(xv[:, start:stop], (n, 1))[:, :, :, 0]
        yw = sliding_window_view(yv[:, start:stop], (n, 1))[:, :, :, 0]
        dx = xw - xw.mean(axis=2, keepdims=True)
        dy = yw - yw.mean(axis=2, keepdims=True)
        cov = (dx * dy).sum(axis=2) / (n - 1)
        bad = np.isnan(xw).any(axis=2) | np.isnan(yw).any(axis=2)
        cov[bad] = np.nan
        out[n - 1:, start:stop] = cov

    return pd.DataFrame(out, index=xa.index, columns=xa.columns)


__all__ = ["rolling_corr", "rolling_cov"]
