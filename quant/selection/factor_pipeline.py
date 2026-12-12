"""Factor Pipeline Module.

Handles factor computation, preprocessing, and cross-sectional extraction.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from quant.factors.basic_library import compute_library_factor, list_library_factors
from quant.factors.preprocess import apply_recipes
from quant.factors.screener import rank_scores, targets_from_ranking

FactorValues = dict[str, dict[str, float]]


class FactorPipeline:
    """Factor computation pipeline.

    Factor computation -> Preprocessing -> Cross-sectional extraction -> Ranking
    """

    def __init__(
        self,
        factor_ids: list[str] | None = None,
        prep: dict[str, Any] | None = None,
        as_of: str | None = None,
    ):
        self.factor_ids = factor_ids or list_library_factors()
        self.prep = prep
        self.as_of = as_of

    def compute(self, panel: dict[str, pd.DataFrame], universe: list[str] | None = None) -> FactorValues:
        """Compute factors for universe at as_of date."""
        factor_values = {}

        for fid in self.factor_ids:
            try:
                frame = compute_library_factor(fid, panel)
                if self.as_of is not None:
                    cutoff = pd.Timestamp(self.as_of)
                    frame = frame[frame.index <= cutoff]
                if frame.empty:
                    continue

                # Cross-sectional extraction
                for col in frame.columns:
                    vals = frame[col].dropna()
                    if vals.empty:
                        continue
                    if fid not in factor_values:
                        factor_values[fid] = {}
                    factor_values[fid][col] = float(vals.iloc[-1])

            except Exception:
                # Skip failed factors
                continue

        # Filter to universe
        if universe:
            for fid in factor_values:
                factor_values[fid] = {k: v for k, v in factor_values[fid].items() if k in universe}

        # Apply preprocessing
        if self.prep and factor_values:
            factor_values = apply_recipes(factor_values, self.prep)

        return factor_values

    def compute_ranked(self, panel: dict[str, pd.DataFrame],
                       universe: list[str] | None = None) -> dict[str, float]:
        """Compute factor values and rank them."""

        factor_values = self.compute(panel, universe)
        ranked = rank_scores(factor_values)
        return dict(ranked)

    def compute_targets(self, panel: dict[str, pd.DataFrame],
                        prices: dict[str, float], cash: float,
                        top_n: int, universe: list[str] | None = None,
                        lot_size: int = 100) -> dict[str, int]:
        """Compute target positions from factor scores."""

        ranked = self.compute_ranked(panel, universe)
        return targets_from_ranking(ranked, prices, cash, top_n=top_n, lot_size=lot_size)


def create_pipeline(
    factor_ids: list[str] | None = None,
    prep: dict[str, Any] | None = None,
    as_of: str | None = None,
) -> FactorPipeline:
    """Factory function to create FactorPipeline."""
    return FactorPipeline(factor_ids=factor_ids, prep=prep, as_of=as_of)
