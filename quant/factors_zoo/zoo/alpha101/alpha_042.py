"""Kakushadze Alpha #42.

Formula (paper appendix): rank(vwap-close) / rank(vwap+close)
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 42.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    safe_div,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_042"

__alpha_meta__ = {
    'id': 'alpha101_042',
    'nickname': 'Kakushadze Alpha #42',
    'theme': ['reversal'],
    'formula_latex': 'rank(vwap-close) / rank(vwap+close)',
    'columns_required': ['close', 'vwap'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 1,
    'notes': '',
}


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    close = panel["close"]
    vwap = panel["vwap"]


    # Helper aliases (local closures keep the file standalone & purity-safe).
    return safe_div(rank(vwap - close), rank(vwap + close))
