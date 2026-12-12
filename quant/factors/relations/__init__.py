"""Non-causal factor lineage and statistical relationship contracts."""

from .graph import FactorNode, FactorRelationGraph, RelationEdge
from .metrics import (
    MetricComputationError,
    MetricResult,
    conditional_ic,
    conditional_rank_ic,
    incremental_rank_ic,
    mutual_information,
    pairwise_correlation,
    partial_correlation,
    pearson_correlation,
)
from .service import FactorRelationService

__all__ = [
    "FactorNode",
    "FactorRelationGraph",
    "FactorRelationService",
    "MetricComputationError",
    "MetricResult",
    "RelationEdge",
    "conditional_ic",
    "conditional_rank_ic",
    "incremental_rank_ic",
    "mutual_information",
    "pairwise_correlation",
    "partial_correlation",
    "pearson_correlation",
]
