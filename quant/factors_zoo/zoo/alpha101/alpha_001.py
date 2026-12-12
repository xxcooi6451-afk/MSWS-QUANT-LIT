"""Kakushadze Alpha #1.

Formula (paper appendix): rank(ts_argmax(SignedPower((returns<0)?stddev(returns,20):close, 2.), 5)) - 0.5
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    signed_power,
    ts_argmax,
    ts_std,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_001"

__alpha_meta__ = {
    'id': 'alpha101_001',
    'nickname': 'Kakushadze Alpha #1',
    'theme': ['reversal', 'volatility'],
    'formula_latex': 'rank(ts_argmax(SignedPower((returns<0)?stddev(returns,20):close, 2.), 5)) - 0.5',
    'columns_required': ['close'],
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


    returns = close.pct_change()
    # Use a real conditional selection: NaN * 0 would otherwise contaminate
    # the close branch before the rolling-standard-deviation warmup completes.
    x = ts_std(returns, 20).where(returns < 0, close)
    return rank(ts_argmax(signed_power(x, 2.0), 5)) - 0.5
