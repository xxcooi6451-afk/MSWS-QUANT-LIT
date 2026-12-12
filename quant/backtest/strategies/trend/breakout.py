"""N 日新高突破策略（趋势启动）。

规则：
  - 今日收盘价 > 前 N 日最高价 → 买入（突破）
  - 今日收盘价 < 前 M 日最低价 → 卖出（止损）
  - 可选：要求突破时放量（成交量 > N 日均量 × 倍数）

参数：
  lookback_high: 新高窗口（默认 20）
  lookback_low:  止损窗口（默认 10）
  volume_mult:   放量倍数（默认 1.5，1.0 表示不要求放量）

适用场景：趋势启动初期、快速上涨
不适用：  震荡市（频繁假突破）、缩量整理
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class BreakoutParams(TypedDict, total=False):
    lookback_high: int
    lookback_low: int
    volume_mult: float


DEFAULT_PARAMS: dict[str, int | float] = {"lookback_high": 20, "lookback_low": 10, "volume_mult": 1.5}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "lookback_high": {"min": 5,  "max": 120, "step": 1, "default": 20},
    "lookback_low":  {"min": 3,  "max": 60,  "step": 1, "default": 10},
    "volume_mult":   {"min": 1.0, "max": 3.0, "step": 0.1, "default": 1.5},
}


@strategy(
    category="trend",
    name="N 日新高突破",
    name_en="N-Day High Breakout",
    description="收盘价突破 N 日最高价买入，跌破 M 日最低价止损",
    suitable=["趋势启动初期", "快速上涨行情"],
    avoid=["震荡市", "缩量整理"],
    risk_level="high",  # 突破失败可能持续下跌
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    n_high = int(p["lookback_high"])
    n_low = int(p["lookback_low"])
    vol_mult = float(p["volume_mult"])

    # 参数合法性校验（防止负数/0导致空切片）
    if n_high < 1 or n_low < 1:
        raise ValueError(f"lookback_high/low 必须 >= 1（got {n_high}/{n_low}）")
    if n_high > len(bars):
        # 数据不足，无法形成完整窗口
        return [0] * len(bars)

    n = len(bars)
    out = [0] * n

    for i in range(n_high, n):
        prev = bars[i - n_high:i]
        prev_max_high = max(b["high"] for b in prev)
        prev_avg_volume = sum(b.get("volume", 0) for b in prev) / n_high

        bar = bars[i]
        # 突破条件
        breakout = bar["close"] > prev_max_high
        if vol_mult > 1.0:
            enough_volume = bar.get("volume", 0) >= prev_avg_volume * vol_mult
            breakout = breakout and enough_volume

        if breakout:
            out[i] = 1
            continue

        # 止损：跌破前 M 日最低
        if i >= n_low:
            prev_low_window = bars[i - n_low:i]
            prev_min_low = min(b["low"] for b in prev_low_window)
            if bar["close"] < prev_min_low:
                out[i] = -1

    return out


METADATA: StrategyMetadata | None = signals.METADATA
