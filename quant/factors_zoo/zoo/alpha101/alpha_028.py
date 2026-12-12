"""Kakushadze Alpha #28.

Formula (paper appendix): scale((correlation(adv20,low,5) + (high+low)/2) - close)
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 28.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    scale,
    ts_corr,
    ts_mean,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_028"

__alpha_meta__ = {
    'id': 'alpha101_028',
    'nickname': 'Kakushadze Alpha #28',
    'theme': ['volume'],
    'formula_latex': 'scale((correlation(adv20,low,5) + (high+low)/2) - close)',
    'columns_required': ['high', 'low', 'close', 'volume'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 25,
    'notes': '',
}


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    close = panel["close"]
    high = panel["high"]
    low = panel["low"]
    volume = panel["volume"]
    adv20 = ts_mean(volume, 20)

    # Helper aliases (local closures keep the file standalone & purity-safe).
    return scale(ts_corr(adv20, low, 5) + (high + low) / 2.0 - close)
