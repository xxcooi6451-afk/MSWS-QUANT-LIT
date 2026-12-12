"""Kakushadze Alpha #43.

Formula (paper appendix): ts_rank(volume/adv20,20) * ts_rank(-1*delta(close,7),8)
Source: Kakushadze (2015), "101 Formulaic Alphas", arXiv:1601.00991, eq. 43.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    delta,
    safe_div,
    ts_mean,
    ts_rank,
)

if TYPE_CHECKING:
    import pandas as pd

ALPHA_ID = "alpha101_043"

__alpha_meta__ = {
    'id': 'alpha101_043',
    'nickname': 'Kakushadze Alpha #43',
    'theme': ['volume', 'momentum'],
    'formula_latex': 'ts_rank(volume/adv20,20) * ts_rank(-1*delta(close,7),8)',
    'columns_required': ['close', 'volume'],
    'extras_required': [],
    'requires_sector': False,
    'universe': ['equity_us'],
    'frequency': ['1D'],
    'decay_horizon': 5,
    'min_warmup_bars': 39,
    'notes': '',
}


def compute(panel: dict) -> pd.DataFrame:
    """Compute the alpha on the OHLCV+ panel and return a wide DataFrame."""
    close = panel["close"]
    volume = panel["volume"]
    adv20 = ts_mean(volume, 20)

    # Helper aliases (local closures keep the file standalone & purity-safe).
    return ts_rank(safe_div(volume, adv20), 20) * ts_rank(-1.0 * delta(close, 7), 8)
