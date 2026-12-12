"""GTJA Alpha 184 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    (RANK(CORR(DELAY((OPEN - CLOSE), 1), CLOSE, 200)) + RANK((OPEN - CLOSE)))

Notes:
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    rank,
    ts_corr,
)

ALPHA_ID = "gtja191_184"

__alpha_meta__ = {
    'id': 'gtja191_184',
    'theme': ['reversal'],
    'formula_latex': 'see body',
    'columns_required': ['open', 'close'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 60,
    'min_warmup_bars': 202,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_184.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    c = panel["close"]
    o = panel["open"]
    left = rank(ts_corr((o - c).shift(1), c, 200))
    right = rank(o - c)
    return left + right
