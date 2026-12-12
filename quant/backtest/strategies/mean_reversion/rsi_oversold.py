"""RSI 超卖反弹策略 — RSI 超卖买入，回升至中值卖出（均值回归兑现）。

规则：
  - RSI < oversold → 买入（超卖，假设反弹）
  - RSI 回升穿过/越过 neutral（中值）→ 卖出（均值回归兑现）
  - 其余持有

与前两个 RSI 策略区分：
  - mean_reversion/rsi_reversal：低 RSI(40) 买 / 高 RSI(60) 卖
  - trend/rsi：超卖(30) 买 / 超买(70) 卖
  - 本策略 rsi_oversold：超卖(30) 买 / 回升至中值(50) 卖，兑现更保守

参数：
  period:            RSI 计算周期（默认 14）
  oversold:          超卖阈值（默认 30）
  neutral:           中值卖出阈值（默认 50）

适用场景：均值回归行情、超跌反弹
不适用：  强趋势行情（RSI 长期低位钝化）
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class RSIOversoldParams(TypedDict, total=False):
    period: int
    oversold: float
    neutral: float


DEFAULT_PARAMS: dict[str, int | float] = {"period": 14, "oversold": 30, "neutral": 50}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "period":   {"min": 2,   "max": 100, "step": 1,  "default": 14},
    "oversold": {"min": 5,   "max": 45,  "step": 1,  "default": 30},
    "neutral":  {"min": 40,  "max": 60,  "step": 1,  "default": 50},
}


def _compute_rsi(bars: list[dict[str, float]], period: int) -> list[float]:
    """计算每根 bar 的 RSI 值（Wilder 平滑），前 period 段填充默认 50。"""
    n = len(bars)
    if n < period + 1:
        return [50.0] * n

    rsi_values = [50.0] * n
    gains = []
    losses = []
    for i in range(1, period + 1):
        delta = bars[i]["close"] - bars[i - 1]["close"]
        gains.append(max(delta, 0))
        losses.append(max(-delta, 0))

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    rs = avg_gain / avg_loss if avg_loss != 0 else 100.0
    rsi_values[period] = 100 - 100 / (1 + rs) if avg_loss != 0 else 100.0

    for i in range(period + 1, n):
        delta = bars[i]["close"] - bars[i - 1]["close"]
        gain = max(delta, 0)
        loss = max(-delta, 0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        rs = avg_gain / avg_loss if avg_loss != 0 else 100.0
        rsi_values[i] = 100 - 100 / (1 + rs) if avg_loss != 0 else 100.0

    return rsi_values


@strategy(
    category="mean_reversion",
    name="RSI 超卖反弹",
    name_en="RSI Oversold Rebound",
    description="RSI 超卖(<30)买入，回升至中值(50)卖出，均值回归兑现",
    suitable=["超跌反弹", "均值回归行情"],
    avoid=["强趋势行情", "RSI 长期低位钝化"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """生成 RSI 超卖反弹信号。

    Args:
        bars: K 线列表，每条至少含 'close' 字段
        params: {"period": 14, "oversold": 30, "neutral": 50}

    Returns:
        信号列表：1=买入, -1=卖出, 0=持有
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    period = int(p["period"])
    oversold = float(p["oversold"])
    neutral = float(p["neutral"])

    if period < 1:
        raise ValueError(f"period 必须 >= 1（got {period}）")
    if not (0 <= oversold < neutral <= 100):
        raise ValueError(
            f"oversold({oversold}) < neutral({neutral}) 且均在 [0,100] 范围")

    n = len(bars)
    if n == 0:
        return []
    if n < period + 2:
        return [0] * n

    out = [0] * n
    rsi_values = _compute_rsi(bars, period)

    for i in range(1, n):
        rsi_prev = rsi_values[i - 1]
        if rsi_prev < oversold:
            out[i] = 1
        elif rsi_prev > neutral:
            out[i] = -1
        else:
            out[i] = 0

    return out


METADATA: StrategyMetadata | None = signals.METADATA
