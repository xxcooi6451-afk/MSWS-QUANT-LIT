"""GTJA Alpha #83.

Formula: (-1*RANK(COVIANCE(RANK(HIGH),RANK(VOLUME),5)))
Source: 国泰君安 191 alpha 研报 (2014), alpha 83."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant.factors_zoo.base import (
    rank,
    ts_cov,
)

if TYPE_CHECKING:
    import pandas as pd

__alpha_meta__ = {
    "id": "gtja191_083",
    "theme": ['volume'],
    "formula_latex": '(-1*RANK(COVIANCE(RANK(HIGH),RANK(VOLUME),5)))',
    "columns_required": ['high', 'volume'],
    "extras_required": [],
    "requires_sector": False,
    "universe": ["equity_cn"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 6,
    "notes": 'Negated rank of 5d cov(rank(high), rank(volume)).',
}

def compute(panel: dict) -> pd.DataFrame:
    return -1.0 * rank(ts_cov(rank(panel["high"]), rank(panel["volume"]), 5))
