"""ATR 止损策略 — 基于真实波幅的移动止损。

规则：
  - ATR = N 日平均真实波幅
  - 入场后，最低价跌破 entry_price - multiplier * ATR → 止损退出
  - 这是风控策略，输入 bars + params，返回止损信号

参数：
  atr_period:  ATR 计算周期（默认 14）
  multiplier:  ATR 倍数（默认 2.0，即 2 倍 ATR 止损）

适用场景：所有策略的标配风控（配合主策略使用）
不适用：  无（风控层强制推荐）

返回：
  0 = 持有（无风控触发）
  -2 = 止损退出（特殊退出码，不同于普通卖出 -1）

用法示例：
  raw_signals = primary_strategy.signals(bars, params)
  risk_signals = atr_stop_signals(bars, raw_signals, params)
  # risk_signals 中 -2 表示止损退出，需要特殊处理
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class ATRStopParams(TypedDict, total=False):
    atr_period: int
    multiplier: float


DEFAULT_PARAMS: dict[str, int | float] = {"atr_period": 14, "multiplier": 2.0}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "atr_period": {"min": 2,  "max": 60,  "step": 1, "default": 14},
    "multiplier": {"min": 0.5, "max": 5.0, "step": 0.1, "default": 2.0},
}


def _compute_atr(bars: list[dict[str, float]], period: int) -> list[float]:
    """计算每根 bar 的 ATR 值（Wilder 平滑）。"""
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


@strategy(
    category="risk",
    name="ATR 止损",
    name_en="ATR Stop Loss",
    description="以真实波幅为基准，入场后最低价跌破 entry - N*ATR 则止损",
    suitable=["所有策略的标配风控"],
    avoid=[],
    risk_level="low",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """生成 ATR 止损信号。

    NOTE: This function is stateless (decorated with @strategy) and CANNOT maintain
    position state across bars. It therefore returns an all-zero list — the ATR stop
    logic is a NO-OP here.  Use apply_atr_stop() for actual stop-loss application.

    Args:
        bars: K 线列表，每条至少含 'close'/'low'/'high' 字段
        params: {"atr_period": 14, "multiplier": 2.0}

    Returns:
        全零列表（无实际止损信号）；风控请调用 apply_atr_stop()
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    atr_period = int(p["atr_period"])
    multiplier = float(p["multiplier"])

    if atr_period < 1:
        raise ValueError(f"atr_period 必须 >= 1（got {atr_period}）")
    if multiplier <= 0:
        raise ValueError(f"multiplier 必须 > 0（got {multiplier}）")

    n = len(bars)
    if n == 0:
        return []
    # Return zeros: this stateless wrapper cannot track positions
    return [0] * n


def apply_atr_stop(bars: list[dict[str, float]], signals_in: list[float], params: dict[str, Any] | None = None) -> list[float]:
    """对原始信号叠加 ATR 止损。

    完整的 ATR 止损实现：
    - 当主策略发出买入信号(1)时，记录入场价
    - 当最低价跌破 entry - multiplier * ATR 时，强制止损(-2)

    Args:
        bars: K 线列表
        signals_in: 原始信号（1=买入, -1=卖出, 0=持有）
        params: {"atr_period": 14, "multiplier": 2.0}

    Returns:
        经过 ATR 止损过滤后的信号
        - 0 = 持有
        - -2 = ATR 止损退出
        （其他信号透传）
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    atr_period = int(p["atr_period"])
    multiplier = float(p["multiplier"])

    if atr_period < 1:
        raise ValueError(f"atr_period 必须 >= 1（got {atr_period}）")
    if multiplier <= 0:
        raise ValueError(f"multiplier 必须 > 0（got {multiplier}）")

    n = len(bars)
    if n != len(signals_in):
        raise ValueError(
            f"bars 和 signals 长度不一致（{n} vs {len(signals_in)}）"
        )

    out = list(signals_in)
    atr_values = _compute_atr(bars, atr_period)

    position_open = False
    entry_price = 0.0
    stop_price = 0.0

    for i in range(atr_period + 1, n):
        bar = bars[i]
        low_price = bar["low"]
        close_price = bar["close"]
        atr = atr_values[i]
        sig = signals_in[i]

        if not position_open:
            # 主策略发出买入信号
            if sig == 1:
                entry_price = close_price
                stop_price = entry_price - multiplier * atr if atr > 0 else 0.0
                position_open = True
                out[i] = 1
            continue

        # 持仓中
        if atr > 0 and low_price < stop_price:
            out[i] = -2  # 止损退出
            position_open = False
        elif sig == -1:
            out[i] = -1  # 主策略卖出信号
            position_open = False
        else:
            out[i] = 0  # 继续持有

    return out


METADATA: StrategyMetadata | None = signals.METADATA
