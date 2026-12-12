"""双均线策略（Dual Moving Average Cross）— 经典趋势跟踪。

规则：
  - 短期均线上穿长期均线 → 买入信号（金叉）
  - 短期均线下穿长期均线 → 卖出信号（死叉）
  - 数据不足时输出 0

参数：
  short: 短期均线周期（默认 5）
  long:  长期均线周期（默认 20）

适用场景：明确的趋势行情
不适用：  震荡市（频繁假信号）

实现说明：
  纯函数实现，不依赖 deploy/core.py。
  P0 阶段 signals() 输入的 bars 来自 SnapshotLoader（无未来数据）。
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class DualMAParams(TypedDict, total=False):
    short: int
    long: int


DEFAULT_PARAMS: dict[str, int] = {"short": 5, "long": 20}
PARAM_RANGES: dict[str, dict[str, int]] = {
    "short": {"min": 2, "max": 60, "step": 1, "default": 5},
    "long":  {"min": 5, "max": 250, "step": 1, "default": 20},
}


@strategy(
    category="trend",
    name="双均线",
    name_en="Dual MA",
    description="短期均线上穿/下穿长期均线时买入/卖出，经典趋势策略",
    suitable=["明确的趋势行情", "中长线持仓"],
    avoid=["震荡市", "频繁假突破"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """生成双均线信号。

    Args:
        bars: K 线列表，每条至少含 'close' 字段
        params: {"short": 5, "long": 20}

    Returns:
        信号列表：1=买入, -1=卖出, 0=持有
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    short_n = int(p["short"])
    long_n = int(p["long"])
    if short_n < 1 or long_n < 1:
        raise ValueError(f"short/long 必须 >= 1（got {short_n}/{long_n}）")
    if short_n >= long_n:
        raise ValueError(f"短期均线({short_n}) 必须小于长期均线({long_n})")

    closes = [b["close"] for b in bars]
    n = len(closes)
    if n == 0:
        return []
    out: list[int] = [0] * n

    def ma(window: int, i: int) -> float | None:
        if i + 1 < window:
            return None
        return sum(closes[i - window + 1:i + 1]) / window

    for i in range(1, n):
        ma_s = ma(short_n, i)
        ma_l = ma(long_n, i)
        ma_s_prev = ma(short_n, i - 1)
        ma_l_prev = ma(long_n, i - 1)

        if None in (ma_s, ma_l, ma_s_prev, ma_l_prev):
            continue

        # After the None check, all values are guaranteed to be float
        assert ma_s is not None and ma_l is not None
        assert ma_s_prev is not None and ma_l_prev is not None

        # 金叉
        if ma_s_prev <= ma_l_prev and ma_s > ma_l:
            out[i] = 1
        # 死叉
        elif ma_s_prev >= ma_l_prev and ma_s < ma_l:
            out[i] = -1

    return out


# 装饰器已附加 METADATA 到 signals 函数
METADATA: StrategyMetadata | None = signals.METADATA
