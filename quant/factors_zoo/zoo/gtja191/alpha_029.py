"""GTJA Alpha #29.

Formula: (CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*VOLUME
Source: 国泰君安 191 alpha 研报 (2014), alpha 29."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    safe_div,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_029",
    "theme": ['momentum', 'volume'],
    "formula_latex": '(CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)*VOLUME',
    "columns_required": ['close', 'volume'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 6,
    "min_warmup_bars": 7,
    "notes": '6d return times current volume.',
}

def compute(panel: dict) -> pd.DataFrame:
    c = panel["close"]
    v = panel["volume"]
    return safe_div(c - c.shift(6), c.shift(6)) * v
