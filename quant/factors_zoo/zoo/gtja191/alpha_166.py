"""GTJA Alpha 166 (国泰君安 191 短周期交易型 alpha 因子, 2014).

Formula (verbatim from the report):
    -20*(20-1)^1.5*SUM(CLOSE/DELAY(CLOSE,1)-1-MEAN(CLOSE/DELAY(CLOSE,1)-1,20),20)/((20-1)*(20-2)*(SUM((CLOSE/DELAY(CLOSE,1)-1)^2,20))^1.5)

Notes: Skewness-style; constants from report.
"""
from __future__ import annotations

from quant.factors_zoo.base import (
    safe_div,
    ts_mean,
)

ALPHA_ID = "gtja191_166"

__alpha_meta__ = {
    'id': 'gtja191_166',
    'theme': ['volatility'],
    'formula_latex': 'see body',
    'columns_required': ['close'],
    'extras_required': [],
    'universe': ['equity_cn'],
    'frequency': ['1d'],
    'decay_horizon': 20,
    'min_warmup_bars': 40,
    'notes': 'Skewness-style; constants from report.',
}


def compute(panel):
    """Compute gtja191_166.

    Args:
        panel: dict[str, pd.DataFrame] with at least the required columns.

    Returns:
        pd.DataFrame with index = panel["close"].index, columns = panel["close"].columns.
    """
    c = panel["close"]
    ret = safe_div(c, c.shift(1)) - 1.0
    m = ts_mean(ret, 20)
    num = (ret - m).rolling(20).sum() * -20.0 * (20.0 - 1.0) ** 1.5
    den = (20.0 - 1.0) * (20.0 - 2.0) * (ret ** 2).rolling(20).sum() ** 1.5
    return safe_div(num, den)
