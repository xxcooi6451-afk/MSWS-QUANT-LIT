"""Export CYQ series as factor-friendly column maps."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from quant.chips.engine import CyqConfig, CyqSnapshot, compute_cyq_series
from quant.chips.metrics import derive_metrics
from quant.chips.peaks import detect_peaks, peak_migration
from quant.chips.phase import classify_phase


def series_factor_rows(
    snapshots: Sequence[CyqSnapshot],
    *,
    phase_window: int = 8,
) -> list[dict[str, Any]]:
    """One row per snapshot with scalar chip factors."""
    rows: list[dict[str, Any]] = []
    for i, snap in enumerate(snapshots):
        m = derive_metrics(snap)
        peaks = detect_peaks(snap)
        hist = snapshots[max(0, i - phase_window + 1): i + 1]
        mig = peak_migration(hist, lookback=len(hist))
        phase = classify_phase(hist) if len(hist) >= 3 else None
        rows.append({
            "date": snap.date,
            "close": snap.close,
            "winner": m.get("profit_ratio"),
            "avg_cost": m.get("avg_cost"),
            "conc70": m.get("concentration70"),
            "conc90": m.get("concentration90"),
            "asr": m.get("asr"),
            "ckdp": m.get("ckdp"),
            "ckdw": m.get("ckdw"),
            "cbw": m.get("cbw"),
            "peak_price": peaks[0].price if peaks else None,
            "peak_mass": peaks[0].mass_ratio if peaks else None,
            "n_peaks": len(peaks),
            "peak_slope_pct": mig.get("slope_pct"),
            "phase": None if phase is None else phase.phase,
            "phase_confidence": None if phase is None else phase.confidence,
            "phase_score": None if phase is None else phase.scores.get(phase.phase),
        })
    return rows


def bars_to_factor_rows(
    bars: Sequence[dict[str, Any]],
    *,
    config: CyqConfig | None = None,
    min_bars: int = 20,
    phase_window: int = 8,
) -> list[dict[str, Any]]:
    """Compute CYQ snapshots and export them with the requested windows."""
    snaps = compute_cyq_series(bars, config=config, min_bars=min_bars)
    return series_factor_rows(snaps, phase_window=phase_window)


__all__ = ["bars_to_factor_rows", "series_factor_rows"]
