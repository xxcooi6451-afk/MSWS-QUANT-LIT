"""Structured chip analysis report for one symbol / window."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from quant.chips.engine import CyqConfig, CyqSnapshot, compute_cyq_series
from quant.chips.metrics import derive_metrics, low_lock_ratio
from quant.chips.peaks import (
    capital_transport,
    detect_peaks,
    morphology,
    peak_migration,
)
from quant.chips.phase import classify_phase


def build_chip_report(
    bars: Sequence[dict[str, Any]],
    *,
    code: str = "",
    config: CyqConfig | None = None,
    min_bars: int = 20,
    histogram: bool = True,
) -> dict[str, Any]:
    """Full report: latest metrics, peaks, migration, phase, optional hist."""
    cfg = config or CyqConfig()
    series = compute_cyq_series(bars, config=cfg, min_bars=min_bars)
    if not series:
        return {
            "ok": False,
            "error": "insufficient bars for CYQ window",
            "code": code,
        }
    cur = series[-1]
    prev = series[-2] if len(series) > 1 else None
    metrics = derive_metrics(cur)
    peaks = detect_peaks(cur)
    morph = morphology(peaks, cur)
    mig = peak_migration(series, lookback=min(10, len(series)))
    phase = classify_phase(series)
    transport = capital_transport(prev, cur) if prev is not None else None

    hist = None
    if histogram:
        norm = cur.normalized()
        # keep only material bins to shrink JSON
        pairs = [
            {"price": round(float(p), 2), "ratio": round(float(r), 6)}
            for p, r in zip(cur.prices, norm, strict=True)
            if r >= 1e-4
        ]
        hist = pairs

    return {
        "ok": True,
        "code": code,
        "config": {"bins": cfg.bins, "lookback": cfg.lookback},
        "asof": cur.date,
        "n_snapshots": len(series),
        "metrics": metrics,
        "peaks": [
            {"price": p.price, "mass_ratio": p.mass_ratio, "bin": p.bin_index}
            for p in peaks
        ],
        "morphology": morph,
        "migration": mig,
        "low_lock_ratio": low_lock_ratio(cur),
        "capital_transport": transport,
        "phase": phase.to_dict(),
        "histogram": hist,
        "disclaimer": (
            "CYQ is a turnover-based probability model of cost distribution; "
            "phase labels are heuristic and not trading advice."
        ),
    }


def snapshots_summary(series: Sequence[CyqSnapshot]) -> list[dict[str, Any]]:
    rows = []
    for snap in series:
        m = derive_metrics(snap)
        peaks = detect_peaks(snap)
        rows.append({
            "date": snap.date,
            "close": snap.close,
            "profit_ratio": m.get("profit_ratio"),
            "avg_cost": m.get("avg_cost"),
            "concentration90": m.get("concentration90"),
            "peak": peaks[0].price if peaks else None,
        })
    return rows


__all__ = ["build_chip_report", "snapshots_summary"]
