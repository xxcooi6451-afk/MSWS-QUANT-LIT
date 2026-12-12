"""Kakushadze Alpha #4.

Formula (paper appendix): -1 * Ts_Rank(rank(low), 9)
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 4.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    ts_rank,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_004"

__alpha_meta__ = {
    'id': 'alpha101_004',
    'nickname': 'Kakushadze Alpha #4',
    'theme': ['reversal'],
    'formula_latex': '-1 * Ts_Rank(rank(low), 9)',
    'columns_required': ['low', 'close'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 9,
    'notes': '',
}


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    low = panel["low"]


    # Helper aliases (local closures keep the file standalone & purity-safe).
    return -1.0 * ts_rank(rank(low), 9)
