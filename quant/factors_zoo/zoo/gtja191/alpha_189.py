"""GTJA Alpha 189 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    MEAN(ABS(CLOSE-MEAN(CLOSE,6)),6)

Notes:
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    ts_mean,
)

ALPHA_ID = "gtja191_189"

__alpha_meta__ = {
    'id': 'gtja191_189',
    'theme': ['volatility'],
    'formula_latex': 'mean(abs(c-mean(c,6)),6)',
    'columns_required': ['close'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 6,
    'min_warmup_bars': 12,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_189.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    c = panel["close"]
    return ts_mean((c - ts_mean(c, 6)).abs(), 6)
