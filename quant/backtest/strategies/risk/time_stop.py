# Time Stop Loss

from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class TimeStopParams(TypedDict, total=False):
    max_holding_bars: int
    min_holding_bars: int


DEFAULT_PARAMS: dict[str, int] = {"max_holding_bars": 60, "min_holding_bars": 1}
PARAM_RANGES: dict[str, dict[str, int]] = {
    "max_holding_bars": {"min": 5, "max": 250, "step": 1, "default": 60},
    "min_holding_bars": {"min": 1, "max": 20, "step": 1, "default": 1},
}


@strategy(
    category="risk",
    name="Time Stop Loss",
    name_en="Time Stop Loss",
    description="Force exit after maximum holding period to avoid opportunity cost",
    suitable=["All strategies", "Prevent capital lockup"],
    avoid=[],
    risk_level="low",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    max_bars = int(p["max_holding_bars"])
    min_bars = int(p["min_holding_bars"])

    if max_bars < min_bars:
        raise ValueError("max_holding_bars must be >= min_holding_bars")

    n = len(bars)
    if n == 0:
        return []

    raw_signals = p.get("signals", [0] * n)
    out = [0] * n
    position_open = False
    entry_bar = -1

    for i in range(n):
        sig = raw_signals[i] if i < len(raw_signals) else 0

        if not position_open:
            if sig == 1:
                out[i] = 1
                position_open = True
                entry_bar = i
            continue

        bars_held = i - entry_bar

        if bars_held >= max_bars:
            out[i] = -1
            position_open = False
        elif bars_held < min_bars and sig == -1:
            out[i] = 0
        elif sig == -1:
            out[i] = -1
            position_open = False
        else:
            out[i] = 0

    return out


METADATA: StrategyMetadata | None = signals.METADATA
