"""GTJA Alpha #44.

Formula: (TSRANK(DECAYLINEAR(CORR(LOW,MEAN(VOLUME,10),7),6),4)+TSRANK(DECAYLINEAR(DELTA(VWAP,3),10),15))
Source: 国泰君安 191 alpha 研报 (2014), alpha 44."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    decay_linear,
    delta,
    safe_div,
    ts_corr,
    ts_mean,
    ts_rank,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_044",
    "theme": ['volume'],
    "formula_latex": '(TSRANK(DECAYLINEAR(CORR(LOW,MEAN(VOLUME,10),7),6),4)+TSRANK(DECAYLINEAR(DELTA(VWAP,3),10),15))',
    "columns_required": ['low', 'volume', 'amount'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 27,
    "notes": 'Sum of two TSRANK terms.',
}

def compute(panel: dict) -> pd.DataFrame:
    l = panel["low"]
    v = panel["volume"]
    vw = safe_div(panel["amount"], v * 100.0 + 1.0)
    t1 = ts_rank(decay_linear(ts_corr(l, ts_mean(v, 10), 7), 6), 4)
    t2 = ts_rank(decay_linear(delta(vw, 3), 10), 15)
    return t1 + t2
