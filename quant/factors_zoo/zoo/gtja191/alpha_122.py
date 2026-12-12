"""GTJA Alpha 122 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    (SMA(SMA(SMA(LOG(CLOSE),13,2),13,2),13,2)-DELAY(...,1))/DELAY(...,1)

Notes: Triple SMA of log close.
"""
from __future__ import annotations

import numpy as np

from quant.factors_zoo.base import (
    safe_div,
)

ALPHA_ID = "gtja191_122"

__alpha_meta__ = {
    'id': 'gtja191_122',
    'theme': ['momentum'],
    'formula_latex': 'see body',
    'columns_required': ['close'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 13,
    'min_warmup_bars': 40,
    'notes': 'Triple SMA of log close.',
}


def compute(panel):
    """Compute gtja191_122.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    def _sma(x, n, m):
        """SMA(x, n, m) per GTJA convention -> ewm with alpha = m/n."""
        return x.ewm(alpha=m / n, adjust=False).mean()
    c = panel["close"]
    s = _sma(_sma(_sma(np.log(c.where(c > 0)), 13, 2), 13, 2), 13, 2)
    return safe_div(s - s.shift(1), s.shift(1))
