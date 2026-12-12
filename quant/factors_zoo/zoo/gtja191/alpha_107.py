"""GTJA Alpha 107 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    (((-1 * RANK((OPEN - DELAY(HIGH, 1)))) * RANK((OPEN - DELAY(CLOSE, 1)))) * RANK((OPEN - DELAY(LOW, 1))))

Notes:
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    rank,
)

ALPHA_ID = "gtja191_107"

__alpha_meta__ = {
    'id': 'gtja191_107',
    'theme': ['reversal'],
    'formula_latex': '-1*rank(open-delay(high,1))*rank(open-delay(close,1))*rank(open-delay(low,1))',
    'columns_required': ['open', 'high', 'low', 'close'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 1,
    'min_warmup_bars': 2,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_107.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    c = panel["close"]
    o = panel["open"]
    h = panel["high"]
    l = panel["low"]
    return (-1.0 * rank(o - h.shift(1))) * rank(o - c.shift(1)) * rank(o - l.shift(1))
