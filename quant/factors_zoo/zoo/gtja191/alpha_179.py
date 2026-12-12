"""GTJA Alpha 179 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    RANK(CORR(VWAP,VOLUME,4))*RANK(CORR(RANK(LOW),RANK(MEAN(VOLUME,50)),12))

Notes:
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    rank,
    ts_corr,
    ts_mean,
    vwap,
)

ALPHA_ID = "gtja191_179"

__alpha_meta__ = {
    'id': 'gtja191_179',
    'theme': ['volume'],
    'formula_latex': 'rank(corr(vwap,v,4))*rank(corr(rank(low),rank(mean(v,50)),12))',
    'columns_required': ['open', 'high', 'low', 'close', 'volume', 'amount'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 50,
    'min_warmup_bars': 62,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_179.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    l = panel["low"]
    v = panel["volume"]
    vw = vwap(panel, "equity_cn")

    return rank(ts_corr(vw, v, 4)) * rank(ts_corr(rank(l), rank(ts_mean(v, 50)), 12))
