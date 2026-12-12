"""GTJA Alpha #91.

Formula: ((-1*RANK((CLOSE-MAX(CLOSE,5))))*RANK(CORR(MEAN(VOLUME,40),LOW,5)))
Source: 国泰君安 191 alpha 研报 (2014), alpha 91."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    ts_corr,
    ts_max,
    ts_mean,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_091",
    "theme": ['volume', 'reversal'],
    "formula_latex": '((-1*RANK((CLOSE-MAX(CLOSE,5))))*RANK(CORR(MEAN(VOLUME,40),LOW,5)))',
    "columns_required": ['close', 'low', 'volume'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 35,
    "notes": '40d mean truncated to 30d.',
}

def compute(panel: dict) -> pd.DataFrame:
    c = panel["close"]
    l = panel["low"]
    v = panel["volume"]
    return -1.0 * rank(c - ts_max(c, 5)) * rank(ts_corr(ts_mean(v, 30), l, 5))
