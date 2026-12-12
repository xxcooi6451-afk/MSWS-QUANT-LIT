"""GTJA Alpha #32.

Formula: (-1 * SUM(RANK(CORR(RANK(HIGH), RANK(VOLUME), 3)), 3))
Source: 国泰君安 191 alpha 研报 (2014), alpha 32."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    ts_corr,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_032",
    "theme": ['volume'],
    "formula_latex": '(-1 * SUM(RANK(CORR(RANK(HIGH), RANK(VOLUME), 3)), 3))',
    "columns_required": ['high', 'volume'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 7,
    "notes": 'Negated 3d sum of rank-corr(rank(high), rank(volume), 3).',
}

def compute(panel: dict) -> pd.DataFrame:
    h = panel["high"]
    v = panel["volume"]
    inner = rank(ts_corr(rank(h), rank(v), 3))
    return -1.0 * inner.rolling(3, min_periods=3).sum()
