"""GTJA Alpha 129 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    SUM((CLOSE-DELAY(CLOSE,1)<0?ABS(CLOSE-DELAY(CLOSE,1)):0),12)

Notes:
"""
from __future__ import annotations

ALPHA_ID = "gtja191_129"

__alpha_meta__ = {
    'id': 'gtja191_129',
    'theme': ['momentum'],
    'formula_latex': 'sum(abs(c-delay(c,1)) if dc<0 else 0,12)',
    'columns_required': ['close'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 12,
    'min_warmup_bars': 13,
    'notes': '',
}


def compute(panel):
    """Compute gtja191_129.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    c = panel["close"]
    dc = c - c.shift(1)
    return (-dc).where(dc < 0, 0.0).rolling(12).sum()
