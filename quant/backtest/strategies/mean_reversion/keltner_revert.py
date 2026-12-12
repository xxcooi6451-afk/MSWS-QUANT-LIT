"""肯特纳通道均值回归 — 触轨后向中轨回归。

规则：
  - 中轨 = EMA(close, period)
  - 上下轨 = 中轨 ± multiplier * ATR
  - 收盘跌破下轨 → 买入；收盘突破上轨 → 卖出

参数：
  period: EMA/ATR 周期（默认 20）
  multiplier: 通道倍数（默认 1.5）
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class KeltnerParams(TypedDict, total=False):
    period: int
    multiplier: float


DEFAULT_PARAMS: dict[str, int | float] = {"period": 20, "multiplier": 1.5}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "period": {"min": 5, "max": 60, "step": 1, "default": 20},
    "multiplier": {"min": 0.5, "max": 4.0, "step": 0.1, "default": 1.5},
}


def _ema(values: list[float], period: int) -> list[float]:
    n = len(values)
    out = [0.0] * n
    if n == 0:
        return out
    alpha = 2.0 / (period + 1)
    out[0] = values[0]
    for i in range(1, n):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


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
    category="mean_reversion",
    name="肯特纳回归",
    name_en="Keltner Reversion",
    description="价格触及肯特纳通道外轨后向中轨回归",
    suitable=["震荡市", "波动扩张后回归"],
    avoid=["强趋势突破行情"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    period = int(p["period"])
    mult = float(p["multiplier"])
    if period < 1:
        raise ValueError(f"period 必须 >= 1（got {period}）")
    if mult <= 0:
        raise ValueError(f"multiplier 必须 > 0（got {mult}）")

    n = len(bars)
    if n == 0:
        return []
    if n < period + 2:
        return [0] * n

    closes = [float(b["close"]) for b in bars]
    mid = _ema(closes, period)
    atr = _atr(bars, period)
    out: list[int] = [0] * n
    for i in range(period + 1, n):
        upper = mid[i] + mult * atr[i]
        lower = mid[i] - mult * atr[i]
        if closes[i] < lower:
            out[i] = 1
        elif closes[i] > upper:
            out[i] = -1
    return out


METADATA: StrategyMetadata | None = signals.METADATA
