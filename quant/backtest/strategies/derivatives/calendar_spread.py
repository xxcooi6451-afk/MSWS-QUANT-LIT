"""Calendar (Inter-Term) Spread Strategy.

Trades the spread between a near and a far contract. The spread is normalised by
the near-month price to make it comparable across contracts, then banded by a
rolling z-score.

  - Spread unusually low  (far cheap / near rich) => long the spread (+1)
  - Spread unusually high                          => exit (-1)

Required bar fields:
  - ``near_price``  near-month contract price
  - ``far_price``   far-month contract price
Optional:
  - ``close``       used for NAV when present, otherwise near_price

Parameters:
  z_window: rolling window for the spread z-score (default 60)
  entry_z:  negative z threshold to go long (default 1.0)
  exit_z:   positive z threshold to exit (default 0.5)

Suitable: liquid futures term structures, seasonal commodities
Avoid:    contracts with delivery/roll distortions
"""
from __future__ import annotations

from typing import Any, TypedDict

import numpy as np

from .._base import StrategyMetadata, strategy


class CalendarSpreadParams(TypedDict, total=False):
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
    name="Calendar Spread",
    name_en="Calendar Spread",
    description="Trade the near/far futures spread with z-score bands",
    suitable=["Liquid term structures", "Seasonal commodities"],
    avoid=["Delivery/roll distortions"],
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
    for field in ("near_price", "far_price"):
        if not all(field in b for b in bars):
            raise ValueError(f"calendar_spread requires a '{field}' field on every bar")

    spread: list[float] = [0.0] * n
    for i, b in enumerate(bars):
        near = float(b["near_price"])
        far = float(b["far_price"])
        spread[i] = (far - near) / near if near > 0 else 0.0

    out = [0] * n
    position_open = False
    for i in range(n):
        if i + 1 < z_window:
            continue
        window = spread[i - z_window + 1:i + 1]
        mu = float(np.mean(window))
        sd = float(np.std(window))
        if sd <= 0:
            continue
        z = (spread[i] - mu) / sd

        if not position_open:
            if z <= -entry_z:
                out[i] = 1
                position_open = True
        else:
            if z >= exit_z:
                out[i] = -1
                position_open = False

    return out


METADATA: StrategyMetadata | None = signals.METADATA
