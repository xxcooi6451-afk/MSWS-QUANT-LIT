"""吊灯止损 — 基于持仓期最高价与 ATR 的跟踪退出。

作为原子 SignalFn：在价格跌破「近期最高 - multiplier*ATR」时发卖出。
作为 overlay：``apply_chandelier_exit(bars, signals_in, params)`` 叠加到主信号。

参数：
  atr_period: ATR 周期（默认 22）
  multiplier: ATR 倍数（默认 3.0）
  lookback: 最高价回看（默认 22）
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class ChandelierParams(TypedDict, total=False):
    atr_period: int
    multiplier: float
    lookback: int


DEFAULT_PARAMS: dict[str, int | float] = {"atr_period": 22, "multiplier": 3.0, "lookback": 22}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "atr_period": {"min": 5, "max": 60, "step": 1, "default": 22},
    "multiplier": {"min": 1.0, "max": 6.0, "step": 0.1, "default": 3.0},
    "lookback": {"min": 5, "max": 60, "step": 1, "default": 22},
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
    category="risk",
    name="吊灯止损",
    name_en="Chandelier Exit",
    description="价格跌破持仓期最高价减去 N 倍 ATR 时强制卖出",
    suitable=["趋势策略风控叠加"],
    avoid=[],
    risk_level="low",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    atr_period = int(p["atr_period"])
    mult = float(p["multiplier"])
    lookback = int(p["lookback"])
    if atr_period < 1 or lookback < 1:
        raise ValueError("atr_period/lookback 必须 >= 1")
    if mult <= 0:
        raise ValueError(f"multiplier 必须 > 0（got {mult}）")

    n = len(bars)
    if n == 0:
        return []
    warm = max(atr_period, lookback)
    if n < warm + 1:
        return [0] * n

    atr = _atr(bars, atr_period)
    out = [0] * n
    for i in range(warm, n):
        highest = max(b["high"] for b in bars[i - lookback + 1:i + 1])
        stop = highest - mult * atr[i]
        if bars[i]["close"] < stop:
            out[i] = -1
    return out


def apply_chandelier_exit(
    bars: list[dict[str, float]], signals_in: list[float], params: dict[str, Any] | None = None
) -> list[float]:
    """叠加吊灯止损：持仓期间触发则改写为卖出。"""
    stops = signals(bars, params)
    n = len(bars)
    if len(signals_in) != n:
        raise ValueError("signals_in 长度必须与 bars 一致")
    out = list(signals_in)
    holding = False
    for i in range(n):
        if out[i] > 0:
            holding = True
        elif out[i] < 0:
            holding = False
        if holding and stops[i] < 0:
            out[i] = -1
            holding = False
    return out


METADATA: StrategyMetadata | None = signals.METADATA
