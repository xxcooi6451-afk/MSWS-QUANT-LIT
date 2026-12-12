"""Cross-Factor Correlation Deduplication

High-correlation factors carry nearly the same information. Before storing a
newly mined factor we compare it against the existing library and skip it if
it is too similar to a better-scoring incumbent.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CorrelationPair:
    """A pair of factors whose correlation exceeds the threshold."""
    factor_a: str
    factor_b: str
    correlation: float


@dataclass
class DedupResult:
    """Outcome of a deduplication pass."""
    kept: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    redundant_pairs: list[CorrelationPair] = field(default_factory=list)


def _to_series(values: Any, index: Any = None) -> pd.Series:
    if isinstance(values, pd.Series):
        return values
    return pd.Series(np.asarray(values, dtype=float),
                     index=index if index is not None else None)


def compute_correlation_matrix(
    factor_values: dict[str, Any],
    method: str = "spearman",
) -> pd.DataFrame:
    """Compute the pairwise correlation matrix of several factors."""
    if not factor_values:
        return pd.DataFrame()
    frame = pd.DataFrame(
        {k: _to_series(v) for k, v in factor_values.items()})
    return frame.corr(method=method)


def find_redundant_pairs(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.8,
) -> list[CorrelationPair]:
    """Return all pairs whose |correlation| exceeds the threshold."""
    pairs: list[CorrelationPair] = []
    if corr_matrix.empty:
        return pairs
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c = corr_matrix.iloc[i, j]
            if pd.isna(c):
                continue
            if abs(float(c)) >= threshold:
                pairs.append(CorrelationPair(cols[i], cols[j], float(c)))
    return pairs


class FactorCorrelationFilter:
    """Greedy correlation-based dedup, keeping the highest-scoring factor."""

    def __init__(self, threshold: float = 0.8, method: str = "spearman"):
        self.threshold = threshold
        self.method = method

    def select_representatives(
        self,
        factor_values: dict[str, Any],
        scores: dict[str, float] | None = None,
        incumbent_values: dict[str, Any] | None = None,
        incumbent_scores: dict[str, float] | None = None,
    ) -> DedupResult:
        """Greedily keep factors that are not redundant with better ones."""
        scores = scores or {}
        incumbent_values = incumbent_values or {}
        incumbent_scores = incumbent_scores or {}

        ordered = sorted(
            factor_values.keys(),
            key=lambda k: (-scores.get(k, 0.0), str(k)))

        kept: list[str] = []
        dropped: list[str] = []
        redundant: list[CorrelationPair] = []

        pool: dict[str, Any] = dict(incumbent_values)
        pool_scores: dict[str, float] = dict(incumbent_scores)

        for key in ordered:
            cand = _to_series(factor_values[key])
            redundant_with = None
            for pk, pv in pool.items():
                pser = _to_series(pv).reindex(cand.index)
                if pser.dropna().empty:
                    continue
                pair = pd.DataFrame({"a": cand, "b": pser}).dropna()
                if len(pair) < 20:
                    continue
                c = pair["a"].corr(pair["b"], method=self.method)
                if pd.notna(c) and abs(float(c)) >= self.threshold:
                    redundant.append(CorrelationPair(key, pk, float(c)))
                    if pool_scores.get(pk, 0.0) >= scores.get(key, 0.0):
                        redundant_with = pk
                        break
            if redundant_with is None:
                kept.append(key)
                pool[key] = cand
                pool_scores[key] = scores.get(key, 0.0)
            else:
                dropped.append(key)

        return DedupResult(kept=kept, dropped=dropped,
                           redundant_pairs=redundant)


def deduplicate_factors(
    factor_values: dict[str, Any],
    scores: dict[str, float] | None = None,
    threshold: float = 0.8,
    method: str = "spearman",
) -> DedupResult:
    """Convenience wrapper around FactorCorrelationFilter."""
    flt = FactorCorrelationFilter(threshold=threshold, method=method)
    return flt.select_representatives(factor_values, scores or {})


__all__ = [
    "CorrelationPair",
    "DedupResult",
    "compute_correlation_matrix",
    "find_redundant_pairs",
    "FactorCorrelationFilter",
    "deduplicate_factors",
]
