"""Research helpers (checklists, absorbed reference utilities)."""

from quant.research.global_ledger import (
    GlobalResearchLedger,
    LedgerConflictError,
    LedgerIntegrityError,
)
from quant.research.hypothesis import (
    HYPOTHESIS_SCHEMA_VERSION,
    HypothesisSpec,
    HypothesisValidator,
    HypothesisVerdict,
    evaluate_falsification,
)
from quant.research.ref_pitfalls import (
    PITFALLS,
    RefPitfall,
    by_category,
    coverage_report,
    unguarded,
)
from quant.research.sequential import SequentialValidationGate

__all__ = [
    "GlobalResearchLedger",
    "LedgerConflictError",
    "LedgerIntegrityError",
    "HYPOTHESIS_SCHEMA_VERSION",
    "HypothesisSpec",
    "HypothesisValidator",
    "HypothesisVerdict",
    "evaluate_falsification",
    "SequentialValidationGate",
    "PITFALLS",
    "RefPitfall",
    "by_category",
    "coverage_report",
    "unguarded",
]
