"""Chip / CYQ cost-distribution analysis (East-Money-aligned core + phase layer)."""

from quant.chips.engine import (
    CyqConfig,
    CyqSnapshot,
    compute_cyq_at,
    compute_cyq_series,
)
from quant.chips.metrics import derive_metrics
from quant.chips.peaks import PeakInfo, detect_peaks, peak_migration
from quant.chips.phase import PhaseResult, classify_phase
from quant.chips.report import build_chip_report

__all__ = [
    "CyqConfig",
    "CyqSnapshot",
    "PeakInfo",
    "PhaseResult",
    "build_chip_report",
    "classify_phase",
    "compute_cyq_at",
    "compute_cyq_series",
    "derive_metrics",
    "detect_peaks",
    "peak_migration",
]
