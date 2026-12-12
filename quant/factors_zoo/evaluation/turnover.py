"""Factor turnover calculation (reference: alphalens)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def factor_turnover(
    factor_panel: pd.DataFrame,
    top_pct: float = 0.2,
) -> float:
    """Compute average turnover of the top factor decile.

    High turnover means the factor signal changes frequently,
    which increases trading costs.

    Args:
        factor_panel: DataFrame with dates as index, symbols as columns.
        top_pct: Percentage of top-ranked symbols to track (default 20%).

    Returns:
        Average turnover rate in [0, 1]. NaN if insufficient data.
    """
    if factor_panel.empty or len(factor_panel) < 2:
        return float("nan")

    top_sets: list[set[str]] = []
    for date in factor_panel.index:
        row = factor_panel.loc[date].dropna()
        if len(row) < 3:
            continue
        n_top = max(1, int(len(row) * top_pct))
        top_symbols = set(row.nlargest(n_top).index)
        top_sets.append(top_symbols)

    if len(top_sets) < 2:
        return float("nan")

    turnovers: list[float] = []
    for i in range(1, len(top_sets)):
        prev, curr = top_sets[i - 1], top_sets[i]
        if prev or curr:
            changed = len(prev.symmetric_difference(curr))
            total = len(prev | curr)
            turnovers.append(changed / total)

    return float(np.mean(turnovers)) if turnovers else float("nan")
