"""GTJA Alpha #24.

Formula: SMA(CLOSE-DELAY(CLOSE,5),5,1)
Source: 国泰君安 191 alpha 研报 (2014), alpha 24."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    delta,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_024",
    "theme": ['momentum'],
    "formula_latex": 'SMA(CLOSE-DELAY(CLOSE,5),5,1)',
    "columns_required": ['close'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 6,
    "notes": 'SMA(5, m=1) of 5d delta(close).',
}

def compute(panel: dict) -> pd.DataFrame:
    c = panel["close"]
    return delta(c, 5).ewm(alpha=1.0 / 5.0, adjust=False).mean()
