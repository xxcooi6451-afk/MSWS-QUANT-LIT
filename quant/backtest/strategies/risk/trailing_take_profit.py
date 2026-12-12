# Trailing Take Profit

from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class TrailingTakeProfitParams(TypedDict, total=False):
    initial_target_pct: float
    trail_trigger_pct: float
    trail_distance_pct: float
    step_take_profit: bool


DEFAULT_PARAMS: dict[str, float | bool] = {
    "initial_target_pct": 0.10,
    "trail_trigger_pct": 0.05,
    "trail_distance_pct": 0.03,
    "step_take_profit": True,
}
PARAM_RANGES: dict[str, dict[str, float | int | str | bool]] = {
    "initial_target_pct": {"min": 0.02, "max": 0.50, "step": 0.01, "default": 0.10},
    "trail_trigger_pct":  {"min": 0.01, "max": 0.20, "step": 0.01, "default": 0.05},
    "trail_distance_pct": {"min": 0.01, "max": 0.20, "step": 0.01, "default": 0.03},
    "step_take_profit":   {"type": "bool", "default": True},
}


@strategy(
    category="risk",
    name="Trailing Take Profit",
    name_en="Trailing Take Profit",
    description="Trailing take profit with optional step-wise profit locking",
    suitable=["Trend following", "Let winners run"],
    avoid=["Mean reversion strategies"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    initial_target = float(p["initial_target_pct"])
    trail_trigger = float(p["trail_trigger_pct"])
    trail_distance = float(p["trail_distance_pct"])
    step_mode = bool(p["step_take_profit"])

    n = len(bars)
    if n == 0:
        return []

    raw_signals = p.get("signals", [0] * n)
    out: list[int] = [0] * n
    position_open = False
    entry_price = 0.0
    peak_price = 0.0
    trail_active = False
    trail_price = 0.0
    locked_profit_levels: list[float] = []

    for i in range(n):
        bar = bars[i]
        close = bar["close"]
        sig = raw_signals[i] if i < len(raw_signals) else 0

        if not position_open:
            if sig == 1:
                out[i] = 1
                position_open = True
                entry_price = close
                peak_price = close
                trail_active = False
                trail_price = 0.0
                locked_profit_levels = []
            continue

        # Update peak
        if close > peak_price:
            peak_price = close

        profit_pct = (close - entry_price) / entry_price if entry_price > 0 else 0.0

        # Activate trailing after trigger
        if not trail_active and profit_pct >= trail_trigger:
            trail_active = True
            trail_price = peak_price * (1 - trail_distance)

        # Update trailing price
        if trail_active:
            new_trail = peak_price * (1 - trail_distance)
            if new_trail > trail_price:
                trail_price = new_trail

        # Check exit conditions
        should_exit = False

        # Step-wise profit locking
        if step_mode and trail_active:
            for level in [0.10, 0.20, 0.30, 0.50, 1.00]:
                if profit_pct >= level and level not in locked_profit_levels:
                    locked_profit_levels.append(level)
                    trail_price = max(trail_price, entry_price * (1 + level * 0.5))

        # Trailing stop hit
        if trail_active and close <= trail_price:
            should_exit = True

        # Initial target hit (before trailing activates)
        if not trail_active and profit_pct >= initial_target:
            should_exit = True

        # Original signal exit
        if sig == -1:
            should_exit = True

        if should_exit:
            out[i] = -1
            position_open = False
        else:
            out[i] = 0

    return out


METADATA: StrategyMetadata | None = signals.METADATA
