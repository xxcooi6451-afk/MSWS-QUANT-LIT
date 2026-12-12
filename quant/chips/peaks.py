"""Multi-peak detection and peak migration on CYQ histograms."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from quant.chips.engine import CyqSnapshot


@dataclass(frozen=True)
class PeakInfo:
    price: float
    mass_ratio: float
    bin_index: int


def detect_peaks(
    snap: CyqSnapshot,
    *,
    max_peaks: int = 3,
    min_prominence: float = 0.02,
    smooth: int = 3,
) -> list[PeakInfo]:
    """Find local maxima on the normalized histogram (smoothed)."""
    mass = snap.normalized()
    if mass.size == 0 or float(mass.sum()) <= 0:
        return []
    if smooth > 1:
        kernel = np.ones(smooth) / smooth
        sm = np.convolve(mass, kernel, mode="same")
    else:
        sm = mass

    candidates: list[tuple[int, float]] = [
        (i, float(sm[i]))
        for i in range(1, len(sm) - 1)
        if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] >= min_prominence
    ]
    if not candidates:
        # Fallback: global max
        i = int(np.argmax(sm))
        return [
            PeakInfo(
                price=float(snap.prices[i]),
                mass_ratio=float(mass[i]),
                bin_index=i,
            )
        ]

    candidates.sort(key=lambda x: x[1], reverse=True)
    peaks: list[PeakInfo] = []
    taken: list[int] = []
    min_sep = max(3, len(sm) // 25)
    for idx, _ in candidates:
        if any(abs(idx - t) < min_sep for t in taken):
            continue
        taken.append(idx)
        peaks.append(
            PeakInfo(
                price=float(snap.prices[idx]),
                mass_ratio=float(mass[idx]),
                bin_index=idx,
            )
        )
        if len(peaks) >= max_peaks:
            break
    return peaks


def morphology(peaks: Sequence[PeakInfo], snap: CyqSnapshot) -> dict:
    """Classify single-peak dense vs multi-peak divergent."""
    if not peaks:
        return {"shape": "empty", "n_peaks": 0, "primary": None, "secondary": None}
    primary = peaks[0]
    secondary = peaks[1] if len(peaks) > 1 else None
    # Density: share of mass within ±5% of primary peak price
    band = (snap.prices >= primary.price * 0.95) & (snap.prices <= primary.price * 1.05)
    dense_ratio = float(snap.normalized()[band].sum())
    if secondary is None or secondary.mass_ratio < primary.mass_ratio * 0.35:
        shape = "single_dense" if dense_ratio >= 0.45 else "single_loose"
    else:
        shape = "double" if len(peaks) == 2 else "multi"
    gap = None
    if secondary is not None:
        mid = (primary.price + secondary.price) / 2.0
        gap = abs(primary.price - secondary.price) / mid if mid else None
    return {
        "shape": shape,
        "n_peaks": len(peaks),
        "primary": primary.price,
        "primary_mass": primary.mass_ratio,
        "secondary": None if secondary is None else secondary.price,
        "secondary_mass": None if secondary is None else secondary.mass_ratio,
        "dense_ratio": dense_ratio,
        "peak_gap_pct": gap,
        "primary_vs_close": (primary.price / snap.close - 1.0) if snap.close else None,
    }


def peak_migration(
    series: Sequence[CyqSnapshot],
    *,
    lookback: int = 5,
) -> dict:
    """Primary-peak price slope over the last ``lookback`` snapshots."""
    if len(series) < 2:
        return {
            "peak_prices": [],
            "slope": None,
            "slope_pct": None,
            "vs_avg_cost_drift": None,
        }
    window = list(series[-lookback:]) if lookback > 0 else list(series)
    prices: list[float] = []
    avg_costs: list[float] = []
    from quant.chips.metrics import derive_metrics

    for snap in window:
        peaks = detect_peaks(snap)
        prices.append(peaks[0].price if peaks else float("nan"))
        m = derive_metrics(snap)
        avg_costs.append(
            float(m["avg_cost"]) if m["avg_cost"] is not None else float("nan")
        )

    valid = [p for p in prices if p == p]
    slope = None
    slope_pct = None
    if len(valid) >= 2:
        slope = (valid[-1] - valid[0]) / (len(valid) - 1)
        slope_pct = (valid[-1] / valid[0] - 1.0) if valid[0] else None

    drift = None
    if prices[-1] == prices[-1] and avg_costs[-1] == avg_costs[-1] and avg_costs[-1]:
        drift = prices[-1] / avg_costs[-1] - 1.0

    return {
        "peak_prices": prices,
        "slope": slope,
        "slope_pct": slope_pct,
        "vs_avg_cost_drift": drift,
    }


def capital_transport(prev: CyqSnapshot, cur: CyqSnapshot) -> dict:
    """Approximate chip mass moved above/below prior avg cost between days."""
    from quant.chips.metrics import derive_metrics

    prev_m = derive_metrics(prev)
    avg = prev_m.get("avg_cost")
    if avg is None or float(prev.chips.sum()) <= 0 or float(cur.chips.sum()) <= 0:
        return {"above_delta": None, "below_delta": None, "net_up": None}
    # Re-binning across different grids: compare mass ratios relative to avg
    # using each day's own grid vs that day's price of ``avg``.
    def _split(snap: CyqSnapshot, pivot: float) -> tuple[float, float]:
        mass = snap.normalized()
        below = float(mass[snap.prices < pivot].sum())
        above = float(mass[snap.prices >= pivot].sum())
        return below, above

    pb, pa = _split(prev, float(avg))
    cb, ca = _split(cur, float(avg))
    return {
        "above_delta": ca - pa,
        "below_delta": cb - pb,
        "net_up": (ca - pa) - (cb - pb),
    }


__all__ = [
    "PeakInfo",
    "capital_transport",
    "detect_peaks",
    "morphology",
    "peak_migration",
]
