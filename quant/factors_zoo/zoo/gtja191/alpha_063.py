"""GTJA Alpha #63.

Formula: SMA(MAX(CLOSE-DELAY(CLOSE,1),0),6,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),6,1)*100
Source: 国泰君安 191 alpha 研报 (2014), alpha 63."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    safe_div,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_063",
    "theme": ['momentum'],
    "formula_latex": 'SMA(MAX(CLOSE-DELAY(CLOSE,1),0),6,1)/SMA(ABS(CLOSE-DELAY(CLOSE,1)),6,1)*100',
    "columns_required": ['close'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 6,
    "min_warmup_bars": 7,
    "notes": 'RSI-6 style.',
}

def compute(panel: dict) -> pd.DataFrame:
    c = panel["close"]
    diff = c - c.shift(1)
    up_part = diff.clip(lower=0)
    abs_part = diff.abs()
    u = up_part.ewm(alpha=1.0 / 6.0, adjust=False).mean()
    a = abs_part.ewm(alpha=1.0 / 6.0, adjust=False).mean()
    return safe_div(u, a) * 100.0
