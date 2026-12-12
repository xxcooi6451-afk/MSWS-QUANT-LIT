"""ATR 突破策略 — 基于真实波幅的突破交易系统。

规则：
  - 真实波幅 TR = max(H - L, |H - PC|, |L - PC|)，PC 为前一日收盘
  - ATR = N 日 TR 均值
  - 向上突破：close > open + k * ATR → 买入
  - 向下突破：close < open - k * ATR → 卖出

参数：
  atr_period: ATR 计算周期（默认 14）
  k:          突破系数（默认 1.5）

适用场景：趋势明确的市场、波动率较大的标的
不适用：  低波动震荡市（假突破频繁）

注：ATR 使用 Wilder 平滑（与 turtle.py 一致的算法）。
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class ATRBreakoutParams(TypedDict, total=False):
    atr_period: int
    k: float


DEFAULT_PARAMS: dict[str, int | float] = {"atr_period": 14, "k": 1.5}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "atr_period": {"min": 2,  "max": 60,  "step": 1, "default": 14},
    "k":          {"min": 0.5, "max": 5.0, "step": 0.1, "default": 1.5},
}


def _compute_atr(bars: list[dict[str, float]], period: int) -> list[float]:
    """计算每根 bar 的 ATR 值（Wilder 平滑）。"""
    n = len(bars)
    if n < period + 1:
        return [0.0] * n

    atr_values = [0.0] * n

    # 计算第一个完整 ATR
    sum_tr = 0.0
    for i in range(1, period + 1):
        h = bars[i]["high"]
        low = bars[i]["low"]
        pc = bars[i - 1]["close"]
        tr = max(h - low, abs(h - pc), abs(low - pc))
        sum_tr += tr
    atr_values[period] = sum_tr / period

    # Wilder 递推
    for i in range(period + 1, n):
        h = bars[i]["high"]
        low = bars[i]["low"]
        pc = bars[i - 1]["close"]
        tr = max(h - low, abs(h - pc), abs(low - pc))
        atr_values[i] = (atr_values[i - 1] * (period - 1) + tr) / period

    return atr_values


@strategy(
    category="trend",
    name="ATR 突破",
    name_en="ATR Breakout",
    description="以真实波幅为波动率基准，收盘价突破 N 倍 ATR 时入场",
    suitable=["趋势明确的市场", "波动率较大的标的"],
    avoid=["低波动震荡市", "假突破频繁"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """生成 ATR 突破信号。

    Args:
        bars: K 线列表，每条至少含 'open'/'close'/'high'/'low' 字段
        params: {"atr_period": 14, "k": 1.5}

    Returns:
        信号列表：1=买入, -1=卖出, 0=持有
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    atr_period = int(p["atr_period"])
    k = float(p["k"])

    # 参数合法性校验
    if atr_period < 1:
        raise ValueError(f"atr_period 必须 >= 1（got {atr_period}）")
    if k <= 0:
        raise ValueError(f"k 必须 > 0（got {k}）")

    n = len(bars)
    if n == 0:
        return []
    if n < atr_period + 2:
        return [0] * n

    out = [0] * n
    atr_values = _compute_atr(bars, atr_period)

    for i in range(atr_period + 1, n):
        bar = bars[i]
        open_price = bar["open"]
        close_price = bar["close"]
        atr = atr_values[i]

        if atr <= 0:
            continue

        upper_threshold = open_price + k * atr
        lower_threshold = open_price - k * atr

        if close_price > upper_threshold:
            out[i] = 1
        elif close_price < lower_threshold:
            out[i] = -1

    return out


METADATA: StrategyMetadata | None = signals.METADATA
