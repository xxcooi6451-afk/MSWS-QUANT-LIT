"""RSI 均值回归策略 — 低 RSI 买入（均值回归假设），高 RSI 卖出。

规则：
  - RSI < lower → 买入（低 RSI 意味着价格相对便宜，均值回归看涨）
  - RSI > upper → 卖出（高 RSI 意味着价格相对昂贵，均值回归看跌）
  - 中间区域持有

参数：
  period: RSI 计算周期（默认 14）
  lower:  买入阈值（默认 40）
  upper:  卖出阈值（默认 60）

适用场景：均值回归行情、震荡市中 RSI 回归中值
不适用：  强趋势行情（RSI 长期偏离均值）

注：此策略与 trend/rsi.py（超买超卖）不同——本策略在低 RSI 买入，
    假设价格会均值回归。
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class RSIReversalParams(TypedDict, total=False):
    period: int
    lower: float
    upper: float


DEFAULT_PARAMS: dict[str, int | float] = {"period": 14, "lower": 40, "upper": 60}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "period": {"min": 2,  "max": 100, "step": 1,  "default": 14},
    "lower": {"min": 10, "max": 45,  "step": 1,  "default": 40},
    "upper": {"min": 55, "max": 90,  "step": 1,  "default": 60},
}


def _compute_rsi(bars: list[dict[str, float]], period: int) -> list[float]:
    """计算每根 bar 的 RSI 值（Wilder 平滑）。"""
    if len(bars) < period + 1:
        return [50.0] * len(bars)

    n = len(bars)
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
    name="RSI 均值回归",
    name_en="RSI Mean Reversion",
    description="低 RSI(<40) 买入、高 RSI(>60) 卖出，基于均值回归假设",
    suitable=["均值回归行情", "震荡市"],
    avoid=["强趋势行情", "RSI 长期钝化场景"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """生成 RSI 均值回归信号。

    Args:
        bars: K 线列表，每条至少含 'close' 字段
        params: {"period": 14, "lower": 40, "upper": 60}

    Returns:
        信号列表：1=买入, -1=卖出, 0=持有
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    period = int(p["period"])
    lower = float(p["lower"])
    upper = float(p["upper"])

    # 参数合法性校验
    if period < 1:
        raise ValueError(f"period 必须 >= 1（got {period}）")
    if not (0 <= lower < upper <= 100):
        raise ValueError(f"lower({lower}) < upper({upper}) 且均在 [0,100] 范围内")

    n = len(bars)
    if n == 0:
        return []
    if n < period + 2:
        return [0] * n

    out = [0] * n
    rsi_values = _compute_rsi(bars, period)

    for i in range(1, n):
        rsi_prev = rsi_values[i - 1]

        # 低 RSI → 买入（均值回归假设）
        if rsi_prev < lower:
            out[i] = 1
        # 高 RSI → 卖出
        elif rsi_prev > upper:
            out[i] = -1
        else:
            out[i] = 0

    return out


METADATA: StrategyMetadata | None = signals.METADATA
