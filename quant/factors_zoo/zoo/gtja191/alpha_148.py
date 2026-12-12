"""GTJA Alpha 148 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    ((RANK(CORR((OPEN), SUM(MEAN(VOLUME,60), 9), 6)) < RANK((OPEN - MIN(OPEN, 14)))) * -1)

Notes:
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    rank,
    ts_corr,
    ts_mean,
    ts_min,
)

ALPHA_ID = "gtja191_148"

__alpha_meta__ = {
    'id': 'gtja191_148',
    'theme': ['volume'],
    'formula_latex': 'see body',
    'columns_required': ['open', 'high', 'low', 'close', 'volume'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 60,
    'min_warmup_bars': 75,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_148.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    o = panel["open"]
    v = panel["volume"]
    left = rank(ts_corr(o, ts_mean(v, 60).rolling(9).sum(), 6))
    right = rank(o - ts_min(o, 14))
    return (left < right).astype("float64") * -1.0
