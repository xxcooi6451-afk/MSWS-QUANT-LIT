"""GTJA Alpha #45.

Formula: (RANK(DELTA((((CLOSE*0.6)+(OPEN*0.4))),1)) * RANK(CORR(VWAP,MEAN(VOLUME,150),15)))
Source: 国泰君安 191 alpha 研报 (2014), alpha 45."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    delta,
    rank,
    safe_div,
    ts_corr,
    ts_mean,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_045",
    "theme": ['volume'],
    "formula_latex": '(RANK(DELTA((((CLOSE*0.6)+(OPEN*0.4))),1)) * RANK(CORR(VWAP,MEAN(VOLUME,150),15)))',
    "columns_required": ['close', 'open', 'volume', 'amount'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 15,
    "min_warmup_bars": 44,
    "notes": '150d MA volume approximated with 30d window.',
}

def compute(panel: dict) -> pd.DataFrame:
    c = panel["close"]
    o = panel["open"]
    v = panel["volume"]
    vw = safe_div(panel["amount"], v * 100.0 + 1.0)
    blend = c * 0.6 + o * 0.4
    return rank(delta(blend, 1)) * rank(ts_corr(vw, ts_mean(v, 30), 15))
