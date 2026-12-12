"""Kakushadze Alpha #75.

Formula (paper appendix): rank(correlation(vwap, volume, 4)) < rank(correlation(rank(low), rank(adv50), 12))
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 75.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    ts_corr,
    ts_mean,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_075"

__alpha_meta__ = {
    'id': 'alpha101_075',
    'nickname': 'Kakushadze Alpha #75',
    'theme': ['volume'],
    'formula_latex': 'rank(correlation(vwap, volume, 4)) < rank(correlation(rank(low), rank(adv50), 12))',
    'columns_required': ['low', 'volume', 'vwap', 'close'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 61,
    'notes': '',
}


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    low = panel["low"]
    volume = panel["volume"]
    vwap = panel["vwap"]
    ts_mean(volume, 5)
    adv50 = ts_mean(volume, 50)

    # Helper aliases (local closures keep the file standalone & purity-safe).
    lhs = rank(ts_corr(vwap, volume, 4))
    rhs = rank(ts_corr(rank(low), rank(adv50), 12))
    return (lhs < rhs).astype(float)
