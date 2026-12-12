"""Factor Analysis Toolkit.

Complete factor research framework: IC analysis, crowding, alpha decay,
turnover, and orthogonality checks.
"""
from __future__ import annotations

from .alpha_decay import AlphaDecayAnalyzer, DecayResult
from .crowding import CrowdingAnalyzer, CrowdingResult
from .ic_analysis import ICAnalyzer, ICResult
from .orthogonality import OrthogonalityChecker, OrthogonalityReport
from .turnover import TurnoverAnalyzer, TurnoverResult

__all__ = [
    "ICAnalyzer", "ICResult",
    "CrowdingAnalyzer", "CrowdingResult",
    "AlphaDecayAnalyzer", "DecayResult",
    "TurnoverAnalyzer", "TurnoverResult",
    "OrthogonalityChecker", "OrthogonalityReport",
]
