"""波动/趋势 Regime 过滤器。

作为原子 SignalFn：高波动或无趋势时输出 0，趋势明确时输出方向提示。
作为 overlay：``apply_regime_filter`` 在不利 regime 下压制买入信号。

参数：
  vol_lookback: 波动回看（默认 20）
  vol_ceiling: 日波动上限，超过视为高波动不利开仓（默认 0.03）
  trend_period: 趋势均线周期（默认 50）
"""
from __future__ import annotations

from math import sqrt
from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class RegimeParams(TypedDict, total=False):
    vol_lookback: int
    vol_ceiling: float
    trend_period: int


DEFAULT_PARAMS: dict[str, int | float] = {
    "vol_lookback": 20,
    "vol_ceiling": 0.03,
    "trend_period": 50,
}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "vol_lookback": {"min": 5, "max": 60, "step": 1, "default": 20},
    "vol_ceiling": {"min": 0.01, "max": 0.1, "step": 0.005, "default": 0.03},
    "trend_period": {"min": 10, "max": 120, "step": 1, "default": 50},
}


def _realized_vol(closes: list[float], i: int, lookback: int) -> float:
    if i < lookback:
        return 0.0
    rets = []
    for j in range(i - lookback + 1, i + 1):
        prev = closes[j - 1]
        if prev <= 0:
            continue
        rets.append(closes[j] / prev - 1.0)
    if len(rets) < 2:
        return 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return sqrt(var)


@strategy(
    category="risk",
    name="Regime 过滤",
    name_en="Regime Filter",
    description="高波动压制开仓；价格在长期均线上方给多头许可信号",
    suitable=["作为装配 overlay 或趋势许可过滤器"],
    avoid=["单独作为主策略收益来源"],
    risk_level="low",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    vol_lb = int(p["vol_lookback"])
    ceiling = float(p["vol_ceiling"])
    trend_n = int(p["trend_period"])
    if vol_lb < 2 or trend_n < 2:
        raise ValueError("vol_lookback/trend_period 必须 >= 2")
    if ceiling <= 0:
        raise ValueError("vol_ceiling 必须 > 0")

    n = len(bars)
    if n == 0:
        return []
    closes = [float(b["close"]) for b in bars]
    out: list[int] = [0] * n
    warm = max(vol_lb, trend_n)
    for i in range(warm, n):
        vol = _realized_vol(closes, i, vol_lb)
        if vol > ceiling:
            out[i] = 0
            continue
        ma = sum(closes[i - trend_n + 1:i + 1]) / trend_n
        if closes[i] >= ma:
            out[i] = 1
        else:
            out[i] = -1
    return out


def apply_regime_filter(
    bars: list[dict[str, float]], signals_in: list[float], params: dict[str, Any] | None = None
) -> list[float]:
    """不利 regime 下将买入信号清零，保留卖出。"""
    regime = signals(bars, params)
    n = len(bars)
    if len(signals_in) != n:
        raise ValueError("signals_in 长度必须与 bars 一致")
    out = list(signals_in)
    for i in range(n):
        if out[i] > 0 and regime[i] <= 0:
            out[i] = 0
    return out


METADATA: StrategyMetadata | None = signals.METADATA
