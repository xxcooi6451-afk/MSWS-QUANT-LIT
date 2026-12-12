"""SuperTrend 策略 — ATR 通道翻转跟踪。

规则：
  - 上轨/下轨 = (H+L)/2 ± multiplier * ATR
  - 收盘上穿下轨转多 → 买入；跌破上轨转空 → 卖出

参数：
  atr_period: ATR 周期（默认 10）
  multiplier: 通道倍数（默认 3.0）
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class SuperTrendParams(TypedDict, total=False):
    atr_period: int
    multiplier: float


DEFAULT_PARAMS: dict[str, int | float] = {"atr_period": 10, "multiplier": 3.0}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "atr_period": {"min": 5, "max": 40, "step": 1, "default": 10},
    "multiplier": {"min": 1.0, "max": 6.0, "step": 0.1, "default": 3.0},
}


def _atr(bars: list[dict[str, float]], period: int) -> list[float]:
    n = len(bars)
    out = [0.0] * n
    if n < period + 1:
        return out
    total = 0.0
    for i in range(1, period + 1):
        high = bars[i]["high"]
        low = bars[i]["low"]
        prev_close = bars[i - 1]["close"]
        total += max(high - low, abs(high - prev_close), abs(low - prev_close))
    out[period] = total / period
    for i in range(period + 1, n):
        high = bars[i]["high"]
        low = bars[i]["low"]
        prev_close = bars[i - 1]["close"]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        out[i] = (out[i - 1] * (period - 1) + tr) / period
    return out


@strategy(
    category="trend",
    name="超级趋势",
    name_en="SuperTrend",
    description="基于 ATR 通道的趋势翻转：站上通道做多，跌破通道做空/平仓",
    suitable=["趋势跟踪", "波动适中标的"],
    avoid=["长时间横盘"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    period = int(p["atr_period"])
    mult = float(p["multiplier"])
    if period < 1:
        raise ValueError(f"atr_period 必须 >= 1（got {period}）")
    if mult <= 0:
        raise ValueError(f"multiplier 必须 > 0（got {mult}）")

    n = len(bars)
    if n == 0:
        return []
    if n < period + 2:
        return [0] * n

    atr = _atr(bars, period)
    out = [0] * n
    trend = 0  # 1 long, -1 short
    final_upper = 0.0
    final_lower = 0.0

    for i in range(period, n):
        mid = (bars[i]["high"] + bars[i]["low"]) / 2.0
        basic_upper = mid + mult * atr[i]
        basic_lower = mid - mult * atr[i]
        if i == period:
            final_upper, final_lower = basic_upper, basic_lower
            trend = 1 if bars[i]["close"] >= mid else -1
            continue

        final_lower = (
            max(basic_lower, final_lower)
            if bars[i - 1]["close"] > final_lower
            else basic_lower
        )
        final_upper = (
            min(basic_upper, final_upper)
            if bars[i - 1]["close"] < final_upper
            else basic_upper
        )

        prev = trend
        if trend >= 0 and bars[i]["close"] < final_lower:
            trend = -1
        elif trend <= 0 and bars[i]["close"] > final_upper:
            trend = 1

        if trend == 1 and prev != 1:
            out[i] = 1
        elif trend == -1 and prev != -1:
            out[i] = -1

    return out


METADATA: StrategyMetadata | None = signals.METADATA
