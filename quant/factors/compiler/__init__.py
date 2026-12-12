"""Factor expression compiler: fast rolling primitives + CSE evaluator."""
from __future__ import annotations

from .executor import CompiledEvaluator
from .fast_ops import rolling_corr, rolling_cov

__all__ = ["CompiledEvaluator", "rolling_corr", "rolling_cov"]
