"""GTJA Alpha 145 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    (MEAN(VOLUME,9)-MEAN(VOLUME,26))/MEAN(VOLUME,12)*100

Notes:
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    safe_div,
    ts_mean,
)

ALPHA_ID = "gtja191_145"

__alpha_meta__ = {
    'id': 'gtja191_145',
    'theme': ['volume'],
    'formula_latex': '(mean(v,9)-mean(v,26))/mean(v,12)*100',
    'columns_required': ['close', 'volume'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 26,
    'min_warmup_bars': 26,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_145.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    v = panel["volume"]
    return safe_div(ts_mean(v, 9) - ts_mean(v, 26), ts_mean(v, 12)) * 100.0
