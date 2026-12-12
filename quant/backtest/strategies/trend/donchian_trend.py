"""双通道唐奇安趋势策略 — 入场/离场窗口分离的通道突破。

规则：
  - 收盘价突破入场通道上轨（N 日最高）→ 买入
  - 收盘价跌破离场通道下轨（M 日最低）→ 卖出
  - 与 turtle 的区别：本策略不内嵌 ATR 止损，仅通道规则

参数：
  entry_period: 入场窗口（默认 20）
  exit_period:  离场窗口（默认 10）
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class DonchianParams(TypedDict, total=False):
    entry_period: int
    exit_period: int


DEFAULT_PARAMS: dict[str, int] = {"entry_period": 20, "exit_period": 10}
PARAM_RANGES: dict[str, dict[str, int]] = {
    "entry_period": {"min": 5, "max": 120, "step": 1, "default": 20},
    "exit_period": {"min": 3, "max": 60, "step": 1, "default": 10},
}


@strategy(
    category="trend",
    name="唐奇安双通道",
    name_en="Donchian Dual Channel",
    description="入场 N 日高点突破买入，离场 M 日低点跌破卖出",
    suitable=["中长期趋势", "波动较大品种"],
    avoid=["窄幅震荡", "频繁假突破"],
    risk_level="high",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    n_entry = int(p["entry_period"])
    n_exit = int(p["exit_period"])
    if n_entry < 1 or n_exit < 1:
        raise ValueError(f"entry/exit_period 必须 >= 1（got {n_entry}/{n_exit}）")

    n = len(bars)
    if n == 0:
        return []
    out = [0] * n
    warm = max(n_entry, n_exit)
    for i in range(warm, n):
        entry_high = max(b["high"] for b in bars[i - n_entry:i])
        exit_low = min(b["low"] for b in bars[i - n_exit:i])
        close = bars[i]["close"]
        if close > entry_high:
            out[i] = 1
        elif close < exit_low:
            out[i] = -1
    return out


METADATA: StrategyMetadata | None = signals.METADATA
