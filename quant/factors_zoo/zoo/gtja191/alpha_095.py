"""GTJA Alpha #95.

Formula: STD(AMOUNT,20)
Source: 国泰君安 191 alpha 研报 (2014), alpha 95."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    ts_std,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_095",
    "theme": ['volatility', 'volume'],
    "formula_latex": 'STD(AMOUNT,20)',
    "columns_required": ['amount'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 20,
    "min_warmup_bars": 21,
    "notes": '20d std of amount.',
}

def compute(panel: dict) -> pd.DataFrame:
    return ts_std(panel["amount"], 20)
