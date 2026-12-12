"""GTJA Alpha #15.

Formula: (OPEN/DELAY(CLOSE,1) - 1)
Source: 国泰君安 191 alpha 研报 (2014), alpha 15."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    safe_div,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_015",
    "theme": ['reversal'],
    "formula_latex": '(OPEN/DELAY(CLOSE,1) - 1)',
    "columns_required": ['open', 'close'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 1,
    "min_warmup_bars": 2,
    "notes": 'Overnight gap return.',
}

def compute(panel: dict) -> pd.DataFrame:
    o = panel["open"]
    c = panel["close"]
    pc = c.shift(1)
    return safe_div(o, pc) - 1.0
