"""Adapter: ResearchReport -> unified decision bundle (plan 4.3)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from quant.selection.signal_fusion import DecisionBundle, fuse_decision

if TYPE_CHECKING:
    from .engine import ResearchReport


def fuse_research_report(
    report: ResearchReport,
    *,
    factor_scores: Mapping[str, float] | None = None,
    ml_scores: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> DecisionBundle:
    """Fuse a multi-analyst research report with factor/ML scores.

    Returns a :class:`DecisionBundle` carrying per-source weights, confidence
    and conflict annotations, ready for the selection/portfolio layer.
    """
    return fuse_decision(
        report.symbol,
        analyst_reports=report.analyst_reports,
        factor_scores=factor_scores,
        ml_scores=ml_scores,
        **kwargs,
    )


__all__ = ["fuse_research_report"]
