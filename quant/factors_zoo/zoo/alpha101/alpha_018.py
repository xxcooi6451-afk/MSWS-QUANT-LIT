"""Kakushadze Alpha #18.

Formula (paper appendix): -1 * rank(stddev(abs(close-open),5) + (close-open) + correlation(close,open,10))
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 18.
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

ALPHA_ID = "alpha101_018"

__alpha_meta__ = {
    'id': 'alpha101_018',
    'nickname': 'Kakushadze Alpha #18',
    'theme': ['volatility'],
    'formula_latex': '-1 * rank(stddev(abs(close-open),5) + (close-open) + correlation(close,open,10))',
    'columns_required': ['open', 'close'],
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
    close = panel["close"]
    open_ = panel["open"]


    # Helper aliases (local closures keep the file standalone & purity-safe).
    diff = (close - open_)
    return -1.0 * rank(ts_std(diff.abs(), 5) + diff + ts_corr(close, open_, 10))
