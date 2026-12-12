"""Futures Basis Strategy.

Annualized basis = (F - S)/S * 365 / days_to_expiry.
  - Deeply negative basis (futures discount) => long futures
  - Deeply positive basis (futures premium)  => step out / short bias

Required bar fields:
  - ``close``  futures price
  - ``spot``   spot (or index) price
  - ``days_to_expiry``  calendar days until the contract expires

Parameters:
  z_window:  rolling window for the basis z-score (default 60)
  entry_z:   negative z threshold to go long (default 1.0)
  exit_z:    positive z threshold to exit (default 0.5)

Suitable: index/commodity futures with a stable term structure
Avoid:    illiquid far months, dividend-heavy single-stock futures
"""
from __future__ import annotations

from typing import Any, TypedDict

import numpy as np

from .._base import StrategyMetadata, strategy


class BasisParams(TypedDict, total=False):
    z_window: int
    entry_z: float
    exit_z: float


DEFAULT_PARAMS = {"z_window": 60, "entry_z": 1.0, "exit_z": 0.5}
PARAM_RANGES = {
    "z_window": {"min": 20, "max": 250, "step": 5, "default": 60},
    "entry_z": {"min": 0.0, "max": 3.0, "step": 0.1, "default": 1.0},
    "exit_z": {"min": 0.0, "max": 3.0, "step": 0.1, "default": 0.5},
}


@strategy(
    category="derivatives",
    name="Futures Basis",
    name_en="Basis Trading",
    description="Trade the annualized futures-spot basis with z-score bands",
    suitable=["Index/commodity futures", "Stable term structure"],
    avoid=["Illiquid far months", "Dividend-heavy single-stock futures"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    z_window = int(p["z_window"])
    entry_z = float(p["entry_z"])
    exit_z = float(p["exit_z"])
    if z_window < 2:
        raise ValueError("z_window must be >= 2")

    n = len(bars)
    if n == 0:
        return []
    for field in ("spot", "days_to_expiry"):
        if not all(field in b for b in bars):
            raise ValueError(f"basis strategy requires a '{field}' field on every bar")

    basis: list[float] = [0.0] * n
    for i, b in enumerate(bars):
        f = float(b["close"])
        s = float(b["spot"])
        dte = float(b["days_to_expiry"])
        if s <= 0 or dte <= 0:
            basis[i] = 0.0
            continue
        # annualized basis (decimal, e.g. 0.05 = +5% p.a.)
        basis[i] = (f - s) / s * 365.0 / dte

    out = [0] * n
    position_open = False
    for i in range(n):
        if i + 1 < z_window:
            continue
        window = basis[i - z_window + 1:i + 1]
        mu = float(np.mean(window))
        sd = float(np.std(window))
        if sd <= 0:
            continue
        z = (basis[i] - mu) / sd

        if not position_open:
            if z <= -entry_z:          # futures cheap vs spot -> long
                out[i] = 1
                position_open = True
        else:
            if z >= exit_z:            # premium rich -> exit
                out[i] = -1
                position_open = False

    return out


METADATA: StrategyMetadata | None = signals.METADATA
