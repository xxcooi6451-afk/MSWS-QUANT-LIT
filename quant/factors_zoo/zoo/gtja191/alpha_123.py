"""GTJA Alpha 123 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    ((RANK(CORR(SUM(((HIGH+LOW)/2),20),SUM(MEAN(VOLUME,60),20),9)) < RANK(CORR(LOW,VOLUME,6))) * -1)

Notes:
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    rank,
    ts_corr,
    ts_mean,
)

ALPHA_ID = "gtja191_123"

__alpha_meta__ = {
    'id': 'gtja191_123',
    'theme': ['volume'],
    'formula_latex': 'see body',
    'columns_required': ['open', 'high', 'low', 'close', 'volume'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 60,
    'min_warmup_bars': 90,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_123.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    h = panel["high"]
    l = panel["low"]
    v = panel["volume"]
    left = rank(ts_corr(((h + l) / 2.0).rolling(20).sum(), ts_mean(v, 60).rolling(20).sum(), 9))
    right = rank(ts_corr(l, v, 6))
    return (left < right).astype("float64") * -1.0
