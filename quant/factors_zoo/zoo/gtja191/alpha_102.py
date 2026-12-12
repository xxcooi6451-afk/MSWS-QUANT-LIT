"""GTJA Alpha 102 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    SMA(MAX(volume-DELAY(volume,1),0),6,1)/SMA(ABS(volume-DELAY(volume,1)),6,1)*100

Notes: SMA(x,n,m) -> x.ewm(alpha=m/n, adjust=False).mean().
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    safe_div,
)

ALPHA_ID = "gtja191_102"

__alpha_meta__ = {
    'id': 'gtja191_102',
    'theme': ['volume'],
    'formula_latex': 'sma(max(volume-delay(volume,1),0),6,1)/sma(abs(volume-delay(volume,1)),6,1)*100',
    'columns_required': ['close', 'volume'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 6,
    'min_warmup_bars': 7,
    'notes': 'SMA(x,n,m) -> x.ewm(alpha=m/n, adjust=False).mean().',
}


def compute(panel):
    """Compute gtja191_102.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    def _sma(x, n, m):
        """SMA(x, n, m) per GTJA convention -> ewm with alpha = m/n."""
        return x.ewm(alpha=m / n, adjust=False).mean()
    v = panel["volume"]
    dv = v - v.shift(1)
    num = _sma(dv.clip(lower=0.0), 6, 1)
    den = _sma(dv.abs(), 6, 1)
    return safe_div(num, den) * 100.0
