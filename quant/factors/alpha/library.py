"""Unified factor library aggregating all template families.

Combines the Alpha 101/158/191 set with the microstructure and alternative
template families and exposes a single registry plus a category report.
"""
from __future__ import annotations

from typing import Any

from quant.factors.alpha import (
    ALPHA101,
    ALPHA158,
    ALPHA191,
    AlphaFactor,
    FactorCategory,
)
from quant.factors.alpha.alternative import ALTERNATIVE_FACTORS
from quant.factors.alpha.microstructure import MICROSTRUCTURE_FACTORS

ALL_FACTORS: list[AlphaFactor] = list(ALPHA191) + list(MICROSTRUCTURE_FACTORS) + list(ALTERNATIVE_FACTORS)


class UnifiedFactorLibrary:
    """Aggregates every template family into a single lookup surface."""

    def __init__(self) -> None:
        self._by_id: dict[str, AlphaFactor] = {}
        self._by_cat: dict[FactorCategory, list[AlphaFactor]] = {}
        self._families: dict[str, list[AlphaFactor]] = {
            "alpha": list(ALPHA191),
            "microstructure": list(MICROSTRUCTURE_FACTORS),
            "alternative": list(ALTERNATIVE_FACTORS),
        }
        for factor in ALL_FACTORS:
            self._by_id[factor.id] = factor
            self._by_cat.setdefault(factor.category, []).append(factor)

    def get(self, factor_id: str) -> AlphaFactor | None:
        return self._by_id.get(factor_id)

    def all(self) -> list[AlphaFactor]:
        return list(ALL_FACTORS)

    def family(self, name: str) -> list[AlphaFactor]:
        return list(self._families.get(name, []))

    def families(self) -> dict[str, int]:
        return {name: len(items) for name, items in self._families.items()}

    def by_category(self, category: FactorCategory) -> list[AlphaFactor]:
        return list(self._by_cat.get(category, []))

    def expressions(self) -> list[str]:
        return [f.expression for f in ALL_FACTORS]

    def valid(self) -> list[AlphaFactor]:
        return [f for f in ALL_FACTORS if f.is_valid]

    def category_report(self) -> dict[str, dict[str, int]]:
        report: dict[str, dict[str, int]] = {}
        for factor in ALL_FACTORS:
            cat = factor.category.value
            entry = report.setdefault(cat, {"total": 0, "valid": 0})
            entry["total"] += 1
            if factor.is_valid:
                entry["valid"] += 1
        return report

    def validate(self) -> dict[str, Any]:
        res: dict[str, Any] = {"total": 0, "valid": 0, "invalid": 0, "by_family": {}, "errors": []}
        for name, items in self._families.items():
            fam = {"total": 0, "valid": 0}
            for f in items:
                res["total"] += 1
                fam["total"] += 1
                if f.is_valid:
                    res["valid"] += 1
                    fam["valid"] += 1
                else:
                    res["invalid"] += 1
                    res["errors"].append({"id": f.id, "expression": f.expression})
            res["by_family"][name] = fam
        return res


library = UnifiedFactorLibrary()


def get_library() -> UnifiedFactorLibrary:
    return library


__all__ = [
    "ALL_FACTORS",
    "UnifiedFactorLibrary",
    "library",
    "get_library",
    "ALPHA101",
    "ALPHA158",
    "ALPHA191",
    "MICROSTRUCTURE_FACTORS",
    "ALTERNATIVE_FACTORS",
]
