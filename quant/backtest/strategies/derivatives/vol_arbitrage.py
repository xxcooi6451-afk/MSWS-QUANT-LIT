"""Volatility Risk Premium Arbitrage.

Ranks the volatility risk premium ``IV - RV`` cross-temporally. When options are
cheap relative to realized moves the underlying is favoured (signal +1); when the
premium is rich, exposure is reduced (signal -1).

Required bar fields:
  - ``close``           underlying close
  - ``iv``              implied volatility (annualized, e.g. 0.25 = 25%)
Optional:
  - ``rv``              realized vol; recomputed from close when absent

Parameters:
  rv_window:   realized-vol window in bars (default 20)
  z_window:    rolling window for the premium z-score (default 60)
  entry_z:     |z| needed to act on the cheap side (default 1.0)
  exit_z:      |z| on the rich side to reduce (default 1.0)

Suitable: liquid option markets, vol mean-reversion
Avoid:    structural vol regime shifts, illiquid strikes
"""
from __future__ import annotations

from typing import Any, TypedDict

import numpy as np

from .._base import StrategyMetadata, strategy


class VolArbParams(TypedDict, total=False):
    rv_window: int
    z_window: int
    entry_z: float
    exit_z: float


DEFAULT_PARAMS = {"rv_window": 20, "z_window": 60, "entry_z": 1.0, "exit_z": 1.0}
PARAM_RANGES = {
    "rv_window": {"min": 5, "max": 60, "step": 1, "default": 20},
    "z_window": {"min": 20, "max": 250, "step": 5, "default": 60},
    "entry_z": {"min": 0.0, "max": 3.0, "step": 0.1, "default": 1.0},
    "exit_z": {"min": 0.0, "max": 3.0, "step": 0.1, "default": 1.0},
}


def _realized_vol(closes: list[float], window: int) -> list[float]:
    n = len(closes)
    out = [0.0] * n
    logret = [0.0] * n
    for i in range(1, n):
        if closes[i - 1] > 0 and closes[i] > 0:
            logret[i] = np.log(closes[i] / closes[i - 1])
    for i in range(window, n):
        w = logret[i - window + 1:i + 1]
        out[i] = float(np.std(w) * np.sqrt(252))
    return out


@strategy(
    category="derivatives",
    name="Volatility Risk Premium Arbitrage",
    name_en="Vol Arbitrage",
    description="Trade the implied-minus-realized volatility premium via z-score bands",
    suitable=["Liquid option markets", "Volatility mean-reversion"],
    avoid=["Structural vol regime shifts", "Illiquid strikes"],
    risk_level="high",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rv_window = int(p["rv_window"])
    z_window = int(p["z_window"])
    entry_z = float(p["entry_z"])
    exit_z = float(p["exit_z"])
    if rv_window < 2 or z_window < 2:
        raise ValueError("rv_window/z_window must be >= 2")

    n = len(bars)
    if n == 0:
        return []
    if not all("iv" in b for b in bars):
        raise ValueError("vol_arbitrage requires an 'iv' field on every bar")

    closes = [float(b["close"]) for b in bars]
    iv = [float(b["iv"]) for b in bars]

    if "rv" in bars[0]:
        rv = [float(b.get("rv", 0.0)) for b in bars]
    else:
        rv = _realized_vol(closes, rv_window)

    premium = np.array([iv[i] - rv[i] for i in range(n)], dtype=float)
    out = [0] * n
    position_open = False

    for i in range(n):
        if i + 1 < z_window:
            continue
        window = premium[i - z_window + 1:i + 1]
        mu = float(np.mean(window))
        sd = float(np.std(window))
        if sd <= 0:
            continue
        z = (premium[i] - mu) / sd

        if not position_open:
            if z <= -entry_z:          # options cheap -> favour underlying
                out[i] = 1
                position_open = True
        else:
            if z >= exit_z:            # premium rich -> step out
                out[i] = -1
                position_open = False

    return out


METADATA: StrategyMetadata | None = signals.METADATA
