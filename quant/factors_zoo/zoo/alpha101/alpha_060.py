"""Kakushadze Alpha #60.

Formula (paper appendix): 0 - (2*scale(rank((((close-low)-(high-close))/(high-low))*volume)) - scale(rank(ts_argmax(close,10))))
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 60.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    safe_div,
    scale,
    ts_argmax,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_060"

__alpha_meta__ = {
    'id': 'alpha101_060',
    'nickname': 'Kakushadze Alpha #60',
    'theme': ['volume'],
    'formula_latex': '0 - (2*scale(rank((((close-low)-(high-close))/(high-low))*volume)) - scale(rank(ts_argmax(close,10))))',
    'columns_required': ['high', 'low', 'close', 'volume'],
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
    high = panel["high"]
    low = panel["low"]
    volume = panel["volume"]


    # Helper aliases (local closures keep the file standalone & purity-safe).
    x = safe_div(((close - low) - (high - close)), (high - low)) * volume
    return 0.0 - (2.0 * scale(rank(x)) - scale(rank(ts_argmax(close, 10))))
