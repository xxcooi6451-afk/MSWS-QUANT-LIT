# Volatility Stop

from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class VolatilityStopParams(TypedDict, total=False):
    atr_period: int
    atr_mult: float
    vol_period: int
    vol_mult: float
    method: str


DEFAULT_PARAMS: dict[str, int | float | str] = {"atr_period": 14, "atr_mult": 2.0, "vol_period": 20, "vol_mult": 2.0, "method": "atr"}
PARAM_RANGES: dict[str, dict[str, int | float | str | list[str]]] = {
    "atr_period": {"min": 5, "max": 60, "step": 1, "default": 14},
    "atr_mult":   {"min": 0.5, "max": 5.0, "step": 0.1, "default": 2.0},
    "vol_period": {"min": 10, "max": 60, "step": 1, "default": 20},
    "vol_mult":   {"min": 0.5, "max": 5.0, "step": 0.1, "default": 2.0},
    "method":     {"choices": ["atr", "historical_vol"]},
}


def _compute_atr(bars: list[dict[str, float]], period: int) -> list[float]:
    n = len(bars)
    if n < period + 1:
        return [0.0] * n
    atr_values = [0.0] * n
    sum_tr = 0.0
    for i in range(1, period + 1):
        h = bars[i]["high"]
        low = bars[i]["low"]
        pc = bars[i - 1]["close"]
        tr = max(h - low, abs(h - pc), abs(low - pc))
        sum_tr += tr
    atr_values[period] = sum_tr / period
    for i in range(period + 1, n):
        h = bars[i]["high"]
        low = bars[i]["low"]
        pc = bars[i - 1]["close"]
        tr = max(h - low, abs(h - pc), abs(low - pc))
        atr_values[i] = (atr_values[i - 1] * (period - 1) + tr) / period
    return atr_values


def _compute_hist_vol(bars: list[dict[str, float]], period: int) -> list[float]:
    n = len(bars)
    if n < period + 1:
        return [0.0] * n
    closes = [b["close"] for b in bars]
    rets = [0.0] + [(closes[i] / closes[i - 1] - 1) for i in range(1, n)]
    vol = [0.0] * n
    for i in range(period, n):
        window = rets[i - period + 1:i + 1]
        mean = sum(window) / period
        var = sum((x - mean) ** 2 for x in window) / period
        vol[i] = var ** 0.5 * (252 ** 0.5)
    return vol


@strategy(
    category="risk",
    name="Volatility Stop",
    name_en="Volatility Stop",
    description="Based on ATR or historical volatility to dynamically adjust stop distance",
    suitable=["Trend strategies", "High volatility instruments"],
    avoid=["Low volatility sideways markets"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    atr_period = int(p["atr_period"])
    atr_mult = float(p["atr_mult"])
    vol_period = int(p["vol_period"])
    vol_mult = float(p["vol_mult"])
    method = str(p["method"])

    if method not in ("atr", "historical_vol"):
        raise ValueError("method must be atr or historical_vol (got " + method + ")")

    n = len(bars)
    if n == 0:
        return []

    atr_vals = _compute_atr(bars, atr_period) if method == "atr" else None
    vol_vals = _compute_hist_vol(bars, vol_period) if method == "historical_vol" else None

    out = [0] * n
    position_open = False
    peak_price = 0.0

    for i in range(n):
        bar = bars[i]
        close = bar["close"]
        raw_signals = p.get("signals", [0] * n)
        sig = raw_signals[i] if i < len(raw_signals) else 0

        if not position_open:
            if sig == 1:
                out[i] = 1
                position_open = True
                peak_price = close
            continue

        peak_price = max(peak_price, close)

        if method == "atr":
            atr = 0.0
            if atr_vals is not None:
                atr = atr_vals[i] if i < len(atr_vals) else 0.0
            stop_dist = atr * atr_mult
            stop_price = peak_price - stop_dist
        else:
            vol = 0.0
            if vol_vals is not None:
                vol = vol_vals[i] if i < len(vol_vals) else 0.0
            stop_dist = close * vol / (252 ** 0.5) * vol_mult
            stop_price = peak_price - stop_dist

        if close <= stop_price or sig == -1:
            out[i] = -1
            position_open = False
        else:
            out[i] = 0

    return out


METADATA: StrategyMetadata | None = signals.METADATA
