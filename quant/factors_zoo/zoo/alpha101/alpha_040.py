"""Kakushadze Alpha #40.

Formula (paper appendix): (-1*rank(stddev(high,10))) * correlation(high,volume,10)
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 40.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    ts_corr,
    ts_std,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_040"

__alpha_meta__ = {
    'id': 'alpha101_040',
    'nickname': 'Kakushadze Alpha #40',
    'theme': ['volatility', 'volume'],
    'formula_latex': '(-1*rank(stddev(high,10))) * correlation(high,volume,10)',
    'columns_required': ['high', 'volume', 'close'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 10,
    'notes': '',
}


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    high = panel["high"]
    volume = panel["volume"]


    # Helper aliases (local closures keep the file standalone & purity-safe).
    return (-1.0 * rank(ts_std(high, 10))) * ts_corr(high, volume, 10)
