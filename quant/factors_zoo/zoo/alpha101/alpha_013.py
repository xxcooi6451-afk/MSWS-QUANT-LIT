"""Kakushadze Alpha #13.

Formula (paper appendix): -1 * rank(covariance(rank(close), rank(volume), 5))
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 13.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    ts_cov,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_013"

__alpha_meta__ = {
    'id': 'alpha101_013',
    'nickname': 'Kakushadze Alpha #13',
    'theme': ['volume'],
    'formula_latex': '-1 * rank(covariance(rank(close), rank(volume), 5))',
    'columns_required': ['close', 'volume'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 5,
    'notes': '',
}


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    close = panel["close"]
    volume = panel["volume"]


    # Helper aliases (local closures keep the file standalone & purity-safe).
    return -1.0 * rank(ts_cov(rank(close), rank(volume), 5))
