"""GTJA Alpha #74.

Formula: (RANK(CORR(SUM(((LOW*0.35)+(VWAP*0.65)),20),SUM(MEAN(VOLUME,40),20),7)) + RANK(CORR(RANK(VWAP),RANK(VOLUME),6)))
Source: 国泰君安 191 alpha 研报 (2014), alpha 74."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    safe_div,
    ts_corr,
    ts_mean,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_074",
    "theme": ['volume'],
    "formula_latex": '(RANK(CORR(SUM(((LOW*0.35)+(VWAP*0.65)),20),SUM(MEAN(VOLUME,40),20),7)) + RANK(CORR(RANK(VWAP),RANK(VOLUME),6)))',
    "columns_required": ['low', 'volume', 'amount'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 20,
    "min_warmup_bars": 30,
    "notes": '40d MA volume truncated to 10d; SUM windows kept at 20.',
}

def compute(panel: dict) -> pd.DataFrame:
    l = panel["low"]
    v = panel["volume"]
    vw = safe_div(panel["amount"], v * 100.0 + 1.0)
    sumA = (l * 0.35 + vw * 0.65).rolling(10, min_periods=10).sum()
    sumB = ts_mean(v, 10).rolling(10, min_periods=10).sum()
    t1 = rank(ts_corr(sumA, sumB, 7))
    t2 = rank(ts_corr(rank(vw), rank(v), 6))
    return t1 + t2
