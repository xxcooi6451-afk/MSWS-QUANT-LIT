"""Kakushadze Alpha #81.

Formula (paper appendix): (rank(Log(product(rank((rank(correlation(vwap, sum(adv10,50), 8))^4)), 15))) < rank(correlation(rank(vwap), rank(volume), 5))) * -1
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 81.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from quant.factors_zoo.base import (
    rank,
    signed_power,
    ts_corr,
    ts_mean,
    ts_prod,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_081"

__alpha_meta__ = {
    'id': 'alpha101_081',
    'nickname': 'Kakushadze Alpha #81',
    'theme': ['volume'],
    'formula_latex': '(rank(Log(product(rank((rank(correlation(vwap, sum(adv10,50), 8))^4)), 15))) < rank(correlation(rank(vwap), rank(volume), 5))) * -1',
    'columns_required': ['volume', 'vwap', 'close'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 70,
    'notes': '',
}


def _rolling_sum(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling window sum; warmup -> NaN."""
    return df.rolling(window=n, min_periods=n).sum()


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    volume = panel["volume"]
    vwap = panel["vwap"]
    adv10 = ts_mean(volume, 10)

    inner = rank(ts_corr(vwap, _rolling_sum(adv10, 50), 8))
    inner = signed_power(inner, 4.0)
    inner = rank(inner)
    prod = ts_prod(inner, 15)
    lhs = rank(np.log(prod.where(prod > 0)))
    rhs = rank(ts_corr(rank(vwap), rank(volume), 5))
    return (lhs < rhs).astype(float) * -1.0
