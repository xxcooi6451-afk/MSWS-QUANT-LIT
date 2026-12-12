"""Scalar metrics derived from a CYQ histogram."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from quant.chips.engine import CyqSnapshot


def _cost_at_mass(prices: np.ndarray, chips: np.ndarray, target: float) -> float:
    """Price where cumulative chip mass first reaches ``target`` (absolute)."""
    if target <= 0:
        return float(prices[0])
    csum = np.cumsum(chips)
    idx = int(np.searchsorted(csum, target, side="left"))
    idx = min(max(idx, 0), len(prices) - 1)
    return float(prices[idx])


def _percent_band(
    prices: np.ndarray, chips: np.ndarray, percent: float
) -> tuple[float, float, float]:
    """Return (low, high, concentration) for central ``percent`` mass."""
    total = float(chips.sum())
    if total <= 0 or percent <= 0 or percent > 1:
        return float("nan"), float("nan"), float("nan")
    lo_mass = total * (1.0 - percent) / 2.0
    hi_mass = total * (1.0 + percent) / 2.0
    lo = _cost_at_mass(prices, chips, lo_mass)
    hi = _cost_at_mass(prices, chips, hi_mass)
    conc = 0.0 if (lo + hi) == 0 else (hi - lo) / (hi + lo)
    return lo, hi, float(conc)


def derive_metrics(snap: CyqSnapshot) -> dict[str, Any]:
    """East-Money style scalars + Chen-Hao style ASR/CKDP/CKDW/CBW."""
    prices = snap.prices
    chips = snap.chips
    total = float(chips.sum())
    close = float(snap.close)
    if total <= 0:
        return {
            "date": snap.date,
            "close": close,
            "turnover": snap.turnover,
            "profit_ratio": None,
            "avg_cost": None,
            "cost70_low": None,
            "cost70_high": None,
            "concentration70": None,
            "cost90_low": None,
            "cost90_high": None,
            "concentration90": None,
            "asr": None,
            "ckdp": None,
            "ckdw": None,
            "cbw": None,
            "profit_turnover_ratio": None,
            "total_mass": 0.0,
        }

    below = float(chips[prices <= close].sum())
    profit_ratio = below / total
    avg_cost = _cost_at_mass(prices, chips, total * 0.5)
    c70_lo, c70_hi, conc70 = _percent_band(prices, chips, 0.7)
    c90_lo, c90_hi, conc90 = _percent_band(prices, chips, 0.9)

    # ASR: chips within ±10% of close
    band = (prices >= close * 0.9) & (prices <= close * 1.1)
    asr = float(chips[band].sum()) / total

    # Cost extremes with material mass
    nonzero = chips > 0
    if nonzero.any():
        p_min = float(prices[nonzero][0])
        p_max = float(prices[nonzero][-1])
    else:
        p_min = float(prices[0])
        p_max = float(prices[-1])
    span = p_max - p_min
    ckdp = 0.0 if span <= 0 else (close - p_min) / span
    ckdw = 0.0 if span <= 0 else (avg_cost - p_min) / span
    cbw = 0.0 if p_min <= 0 else (p_max - p_min) / p_min

    ptr = profit_ratio / snap.turnover if snap.turnover > 1e-8 else None

    return {
        "date": snap.date,
        "close": close,
        "turnover": snap.turnover,
        "profit_ratio": float(profit_ratio),
        "avg_cost": float(avg_cost),
        "cost70_low": c70_lo,
        "cost70_high": c70_hi,
        "concentration70": conc70,
        "cost90_low": c90_lo,
        "cost90_high": c90_hi,
        "concentration90": conc90,
        "asr": asr,
        "ckdp": float(ckdp),
        "ckdw": float(ckdw),
        "cbw": float(cbw),
        "profit_turnover_ratio": None if ptr is None else float(ptr),
        "total_mass": total,
        "cost_min": p_min,
        "cost_max": p_max,
    }


def low_lock_ratio(snap: CyqSnapshot, *, quantile: float = 0.3) -> float:
    """Share of chips sitting in the lowest ``quantile`` of the price grid."""
    total = float(snap.chips.sum())
    if total <= 0:
        return 0.0
    n = max(1, int(len(snap.chips) * quantile))
    return float(snap.chips[:n].sum()) / total


__all__ = ["derive_metrics", "low_lock_ratio"]
