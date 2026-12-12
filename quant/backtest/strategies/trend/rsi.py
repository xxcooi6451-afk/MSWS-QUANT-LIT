"""RSI 超买超卖策略（趋势跟踪版）— RSI 极端值作为买卖信号。

规则：
  - RSI < oversold → 买入（超卖反弹）
  - RSI > overbought → 卖出（超买回落）
  - 中间区域持有

参数：
  period:     RSI 计算周期（默认 14）
  overbought: 超买阈值（默认 70）
  oversold:   超卖阈值（默认 30）

适用场景：趋势反转点捕捉、均值回归行情
不适用：  强趋势行情（RSI 长期高位/低位钝化）

注：本实现采用前一期 RSI 判断（避免同 bar 金叉死叉同时发）。
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class RSIParams(TypedDict, total=False):
    period: int
    overbought: float
    oversold: float


DEFAULT_PARAMS: dict[str, int | float] = {"period": 14, "overbought": 70, "oversold": 30}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "period":     {"min": 2,  "max": 100, "step": 1,  "default": 14},
    "overbought": {"min": 50, "max": 95,  "step": 1,  "default": 70},
    "oversold":   {"min": 5,  "max": 50,  "step": 1,  "default": 30},
}


def _compute_rsi(bars: list[dict[str, float]], period: int) -> list[float]:
    """计算每根 bar 的 RSI 值（返回列表长度与 bars 相同）。"""
    if len(bars) < period + 1:
        return [50.0] * len(bars)

    n = len(bars)
    rsi_values = [50.0] * n

    # 初始化：计算第一个完整 period 的平均涨跌幅
    gains = []
    losses = []
    for i in range(1, period + 1):
        delta = bars[i]["close"] - bars[i - 1]["close"]
        gains.append(max(delta, 0))
        losses.append(max(-delta, 0))

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    # 计算第一个完整 RSI
    rs = avg_gain / avg_loss if avg_loss != 0 else 100.0
    rsi_values[period] = 100 - 100 / (1 + rs) if avg_loss != 0 else 100.0

    # 递推计算后续 RSI（ Wilder 平滑）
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
    category="trend",
    name="RSI 超买超卖",
    name_en="RSI Overbought/Oversold",
    description="RSI 超买超卖(overbought/oversold)策略：RSI 低于超卖阈值买入，高于超买阈值卖出",
    suitable=["均值回归行情", "反转信号捕捉"],
    avoid=["强趋势行情", "RSI 长期钝化场景"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """生成 RSI 超买超卖信号。

    Args:
        bars: K 线列表，每条至少含 'close' 字段
        params: {"period": 14, "overbought": 70, "oversold": 30}

    Returns:
        信号列表：1=买入, -1=卖出, 0=持有
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    period = int(p["period"])
    overbought = float(p["overbought"])
    oversold = float(p["oversold"])

    # 参数合法性校验
    if period < 1:
        raise ValueError(f"period 必须 >= 1（got {period}）")
    if not (0 <= oversold < overbought <= 100):
        raise ValueError(f"oversold({oversold}) < overbought({overbought}) 且均在 [0,100] 范围内")

    n = len(bars)
    if n == 0:
        return []
    if n < period + 2:
        return [0] * n

    out = [0] * n
    rsi_values = _compute_rsi(bars, period)

    for i in range(1, n):
        rsi_prev = rsi_values[i - 1]
        rsi_values[i]

        # 超卖 → 买入（前一期 RSI 在超卖区）
        if rsi_prev < oversold:
            out[i] = 1
        # 超买 → 卖出（前一期 RSI 在超买区）
        elif rsi_prev > overbought:
            out[i] = -1
        # 中间区域持有
        else:
            out[i] = 0

    return out


METADATA: StrategyMetadata | None = signals.METADATA
