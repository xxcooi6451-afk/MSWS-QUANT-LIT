"""GTJA Alpha #36.

Formula: RANK(SUM(CORR(RANK(VOLUME), RANK(VWAP), 6), 2))
Source: 国泰君安 191 alpha 研报 (2014), alpha 36."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    safe_div,
    ts_corr,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_036",
    "theme": ['volume'],
    "formula_latex": 'RANK(SUM(CORR(RANK(VOLUME), RANK(VWAP), 6), 2))',
    "columns_required": ['volume', 'amount'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 6,
    "min_warmup_bars": 8,
    "notes": 'Rolling 6d corr summed over 2 days then ranked.',
}

def compute(panel: dict) -> pd.DataFrame:
    v = panel["volume"]
    vw = safe_div(panel["amount"], v * 100.0 + 1.0)
    inner = ts_corr(rank(v), rank(vw), 6)
    return rank(inner.rolling(2, min_periods=2).sum())
