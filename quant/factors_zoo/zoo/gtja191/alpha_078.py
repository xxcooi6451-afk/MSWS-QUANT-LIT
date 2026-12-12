"""GTJA Alpha #78.

Formula: ((HIGH+LOW+CLOSE)/3-MA((HIGH+LOW+CLOSE)/3,12))/(0.015*MEAN(ABS(CLOSE-MA((HIGH+LOW+CLOSE)/3,12)),12))
Source: 国泰君安 191 alpha 研报 (2014), alpha 78."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    safe_div,
    ts_mean,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_078",
    "theme": ['reversal'],
    "formula_latex": '((HIGH+LOW+CLOSE)/3-MA((HIGH+LOW+CLOSE)/3,12))/(0.015*MEAN(ABS(CLOSE-MA((HIGH+LOW+CLOSE)/3,12)),12))',
    "columns_required": ['high', 'low', 'close'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 12,
    "min_warmup_bars": 23,
    "notes": 'CCI-12 style.',
}

def compute(panel: dict) -> pd.DataFrame:
    h = panel["high"]
    l = panel["low"]
    c = panel["close"]
    typ = (h + l + c) / 3.0
    ma = ts_mean(typ, 12)
    md = ts_mean((c - ma).abs(), 12)
    return safe_div(typ - ma, 0.015 * md)
