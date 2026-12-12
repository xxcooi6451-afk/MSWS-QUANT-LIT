"""GTJA Alpha 185 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    RANK((-1*((1-(OPEN/CLOSE))^2)))

Notes:
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    rank,
    safe_div,
)

ALPHA_ID = "gtja191_185"

__alpha_meta__ = {
    'id': 'gtja191_185',
    'theme': ['reversal'],
    'formula_latex': 'rank(-1*(1-open/close)^2)',
    'columns_required': ['open', 'close'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 1,
    'min_warmup_bars': 1,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_185.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    c = panel["close"]
    o = panel["open"]
    return rank(-1.0 * (1.0 - safe_div(o, c)) ** 2)
