"""Build out-of-sample, non-causal relationships between factor panels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .graph import FactorRelationGraph, RelationEdge
from .metrics import (
    MetricComputationError,
    MetricResult,
    _aligned_panels,
    conditional_rank_ic,
    incremental_rank_ic,
    mutual_information,
    pairwise_correlation,
)


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass
class FactorRelationService:
    """Measure each relation independently on the same OOS observations."""

    graph: FactorRelationGraph
    min_samples: int = 20
    min_assets: int = 4
    min_periods: int = 4
    stability_blocks: int = 4
    mi_bins: int = 10

    def __post_init__(self) -> None:
        for value, name in (
            (self.min_samples, "min_samples"),
            (self.min_assets, "min_assets"),
            (self.min_periods, "min_periods"),
            (self.stability_blocks, "stability_blocks"),
        ):
            _positive_int(value, name)
        if (
            isinstance(self.mi_bins, bool)
            or not isinstance(self.mi_bins, int)
            or self.mi_bins < 2
        ):
            raise ValueError("mi_bins must be an integer >= 2")

    def build_pair(
        self,
        source_id: str,
        target_id: str,
        source: pd.DataFrame,
        target: pd.DataFrame,
        forward_returns: pd.DataFrame,
        *,
        window: int = 20,
        validation_ratio: float = 0.25,
        regime: str = "all",
        regime_mask: pd.Series | None = None,
    ) -> list[RelationEdge]:
        """Build four distinct relations without using development observations."""
        _positive_int(window, "window")
        if not source_id or not target_id or source_id == target_id:
            raise ValueError("relation endpoints must be distinct and non-empty")
        if not regime:
            raise ValueError("regime must be non-empty")
        if (
            isinstance(validation_ratio, bool)
            or not isinstance(validation_ratio, (int, float))
            or not 0.0 < float(validation_ratio) < 1.0
        ):
            raise ValueError("validation_ratio must be strictly between 0 and 1")

        aligned = _aligned_panels({
            "source": source,
            "target": target,
            "forward": forward_returns,
        })
        index = aligned["source"].index
        validation_count = int(len(index) * float(validation_ratio))
        split = len(index) - validation_count
        if validation_count < 1 or split < 1:
            raise MetricComputationError("out-of-sample split has no observations")

        oos_index = index[split:]
        if regime_mask is not None:
            if not isinstance(regime_mask, pd.Series):
                raise MetricComputationError("regime_mask must be a pandas Series")
            if not regime_mask.index.is_unique:
                raise MetricComputationError("regime_mask index must be unique")
            selected = regime_mask.reindex(oos_index)
            if selected.isna().any():
                raise MetricComputationError(
                    "regime_mask must cover every OOS observation"
                )
            oos_index = oos_index[selected.astype(bool).to_numpy()]
        if oos_index.empty:
            raise MetricComputationError("regime has no OOS observations")
        oos_index = oos_index[-window:]

        panels = {
            name: panel.loc[oos_index]
            for name, panel in aligned.items()
        }
        metadata: dict[str, Any] = {
            "sample": "out_of_sample",
            "date_start": str(pd.Timestamp(oos_index[0]).date()),
            "date_end": str(pd.Timestamp(oos_index[-1]).date()),
            "validation_ratio": float(validation_ratio),
            "requested_window": window,
            "development_window": min(window, split),
            "aligned_assets": len(aligned["source"].columns),
        }
        source_values = panels["source"].to_numpy(dtype=float).ravel(order="C")
        target_values = panels["target"].to_numpy(dtype=float).ravel(order="C")
        measurements = (
            (
                "statistical",
                pairwise_correlation(
                    source_values,
                    target_values,
                    method="spearman",
                    min_samples=self.min_samples,
                    stability_blocks=self.stability_blocks,
                ),
            ),
            (
                "statistical",
                mutual_information(
                    source_values,
                    target_values,
                    n_bins=self.mi_bins,
                    min_samples=self.min_samples,
                    stability_blocks=self.stability_blocks,
                ),
            ),
            (
                "conditional",
                conditional_rank_ic(
                    panels["source"],
                    panels["target"],
                    panels["forward"],
                    min_assets=self.min_assets,
                    min_periods=self.min_periods,
                    stability_blocks=self.stability_blocks,
                ),
            ),
            (
                "combination",
                incremental_rank_ic(
                    panels["source"],
                    panels["target"],
                    panels["forward"],
                    min_assets=self.min_assets,
                    min_periods=self.min_periods,
                    stability_blocks=self.stability_blocks,
                ),
            ),
        )
        edges = [
            self._make_edge(
                source_id,
                target_id,
                relation_type,
                result,
                window=len(oos_index),
                regime=regime,
                metadata=metadata,
            )
            for relation_type, result in measurements
        ]
        for edge in edges:
            self.graph.add_edge(edge)
        return edges

    def _make_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        result: MetricResult,
        *,
        window: int,
        regime: str,
        metadata: dict[str, Any],
    ) -> RelationEdge:
        return RelationEdge(
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            method=result.method,
            window=window,
            regime=regime,
            effect_size=result.effect_size,
            stability=result.stability,
            p_value=result.p_value,
            sample_count=result.sample_count,
            evidence_snapshot_id=self.graph.evidence_snapshot_id,
            metadata={**metadata, **result.metadata},
        )


__all__ = ["FactorRelationService"]
