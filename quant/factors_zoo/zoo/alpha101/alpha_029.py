"""Kakushadze Alpha #29.

Formula (paper appendix): min(product(rank(rank(scale(log(sum(ts_min(rank(rank(-1*rank(delta(close-1,5)))),2),1))))),1),5) + ts_rank(delay(-1*returns,6),5)
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 29.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from quant.factors_zoo.base import (
    delta,
    rank,
    scale,
    ts_min,
    ts_prod,
    ts_rank,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_029"

__alpha_meta__ = {
    'id': 'alpha101_029',
    'nickname': 'Kakushadze Alpha #29',
    'theme': ['reversal', 'volume'],
    'formula_latex': 'min(product(rank(rank(scale(log(sum(ts_min(rank(rank(-1*rank(delta(close-1,5)))),2),1))))),1),5) + ts_rank(delay(-1*returns,6),5)',
    'columns_required': ['close', 'volume'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 12,
    'notes': '',
}


def _rolling_sum(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling window sum; warmup -> NaN."""
    return df.rolling(window=n, min_periods=n).sum()


def _delay(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Backward shift by n (lookahead-safe; n>=1 required)."""
    if n < 1:
        raise ValueError("delay requires n >= 1 (lookahead ban)")
    return df.shift(n)


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    close = panel["close"]
    returns = close.pct_change()
    inner = rank(rank(-1.0 * rank(delta(close - 1.0, 5))))
    inner = ts_min(inner, 2)
    inner = _rolling_sum(inner, 1)
    inner = np.log(inner.where(inner > 0))
    inner = scale(inner)
    inner = rank(rank(inner))
    inner = ts_prod(inner, 1)
    term1 = ts_min(inner, 5)
    term2 = ts_rank(_delay(-1.0 * returns, 6), 5)
    return term1 + term2
