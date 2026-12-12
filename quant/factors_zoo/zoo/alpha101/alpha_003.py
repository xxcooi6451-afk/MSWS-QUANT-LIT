"""Kakushadze Alpha #3.

Formula (paper appendix): -1 * correlation(rank(open), rank(volume), 10)
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 3.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    ts_corr,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_003"

__alpha_meta__ = {
    'id': 'alpha101_003',
    'nickname': 'Kakushadze Alpha #3',
    'theme': ['volume', 'reversal'],
    'formula_latex': '-1 * correlation(rank(open), rank(volume), 10)',
    'columns_required': ['open', 'volume', 'close'],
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
    open_ = panel["open"]
    volume = panel["volume"]


    # Helper aliases (local closures keep the file standalone & purity-safe).
    return -1.0 * ts_corr(rank(open_), rank(volume), 10)
