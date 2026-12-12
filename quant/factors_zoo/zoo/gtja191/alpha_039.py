"""GTJA Alpha #39.

Formula: ((RANK(DECAYLINEAR(DELTA(CLOSE,2),8)) - RANK(DECAYLINEAR(CORR(((VWAP*0.3)+(OPEN*0.7)),SUM(MEAN(VOLUME,180),37),14),12)))*-1)
Source: 国泰君安 191 alpha 研报 (2014), alpha 39."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    decay_linear,
    delta,
    rank,
    safe_div,
    ts_corr,
    ts_mean,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_039",
    "theme": ['volume'],
    "formula_latex": '((RANK(DECAYLINEAR(DELTA(CLOSE,2),8)) - RANK(DECAYLINEAR(CORR(((VWAP*0.3)+(OPEN*0.7)),SUM(MEAN(VOLUME,180),37),14),12)))*-1)',
    "columns_required": ['close', 'open', 'volume', 'amount'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 14,
    "min_warmup_bars": 63,
    "notes": '180d / 37d windows approximated with 30d / 10d. See notes.',
}

def compute(panel: dict) -> pd.DataFrame:
    c = panel["close"]
    o = panel["open"]
    v = panel["volume"]
    vw = safe_div(panel["amount"], v * 100.0 + 1.0)
    p1 = rank(decay_linear(delta(c, 2), 8))
    blend = vw * 0.3 + o * 0.7
    vmean = ts_mean(v, 30).rolling(10, min_periods=10).sum()
    p2 = rank(decay_linear(ts_corr(blend, vmean, 14), 12))
    return -1.0 * (p1 - p2)
