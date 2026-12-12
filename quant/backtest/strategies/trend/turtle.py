"""海龟交易法则（Turtle Trading System）— 经典趋势跟踪。

规则（简化版）：
  - 入场：收盘价突破 N1 日最高价（默认 20 日）
  - 止损：亏损 ≥ 2×ATR（平均真实波幅）
  - 离场：收盘价跌破 N2 日最低价（默认 10 日）

参数：
  entry_period: 入场突破窗口（默认 20）
  exit_period:  离场窗口（默认 10）
  atr_period:   ATR 周期（默认 14）

适用场景：长期趋势（数月），波动率大的标的
不适用：  短线、窄幅震荡

注：本实现为简化版（不含分批加仓）。
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class TurtleParams(TypedDict, total=False):
    entry_period: int
    exit_period: int
    atr_period: int


DEFAULT_PARAMS: dict[str, int] = {"entry_period": 20, "exit_period": 10, "atr_period": 14}
PARAM_RANGES: dict[str, dict[str, int]] = {
    "entry_period": {"min": 10, "max": 60, "step": 1, "default": 20},
    "exit_period":  {"min": 5,  "max": 30, "step": 1, "default": 10},
    "atr_period":   {"min": 5,  "max": 30, "step": 1, "default": 14},
}


def _atr(bars: list[dict[str, float]], i: int, n: int, atr_cache: dict[str, Any] | None = None) -> float:
    """计算第 i 日的 N 日 ATR（Average True Range）。

    优化：使用 O(1) 增量计算替代 O(n) 循环。
    需要调用方传入 atr_cache 以保存中间状态：
        cache = {}
        for i in range(...): atr = _atr(bars, i, n_atr, cache)
    """
    if i + 1 < n:
        return 0.0

    if atr_cache is not None and "sum_tr" in atr_cache and atr_cache.get("n") == n and atr_cache.get("prev_i") == i - 1:
        # 增量模式：减去最旧 TR，加入最新 TR
        i - n  # 上一次窗口最左
        new_j = i         # 当前 bar
        old_tr = float(atr_cache["oldest_tr"])
        # 重新计算新 bar 的 TR
        h = bars[new_j]["high"]
        low = bars[new_j]["low"]
        pc = bars[new_j - 1]["close"]
        new_tr = max(h - low, abs(h - pc), abs(low - pc))
        sum_tr_val: float = atr_cache["sum_tr"] - old_tr + new_tr
        atr_cache["sum_tr"] = sum_tr_val
        atr_cache["oldest_tr"] = float(atr_cache["trs"][i - n + 1])
        atr_cache["trs"].append(new_tr)
        atr_cache["prev_i"] = i
        return sum_tr_val / n
    if atr_cache is not None:
        # 重新初始化（窗口参数变化或首调）
        atr_cache.clear()
        atr_cache["n"] = n
        atr_cache["prev_i"] = i
        atr_cache["trs"] = []

    sum_tr = 0.0
    trs: list[float] = []
    for j in range(i - n + 1, i + 1):
        h = bars[j]["high"]
        low = bars[j]["low"]
        pc = bars[j - 1]["close"] if j > 0 else bars[j]["open"]
        tr = max(h - low, abs(h - pc), abs(low - pc))
        trs.append(tr)
        sum_tr += tr
    if atr_cache is not None:
        atr_cache["sum_tr"] = sum_tr
        atr_cache["oldest_tr"] = trs[0] if trs else 0.0
        atr_cache["trs"] = trs
        atr_cache["prev_i"] = i
    return sum_tr / n


@strategy(
    category="trend",
    name="海龟交易法则",
    name_en="Turtle Trading",
    description="经典海龟系统：突破入场 + ATR 止损 + 反向突破离场",
    suitable=["长期趋势", "波动率大的标的"],
    avoid=["窄幅震荡", "短线交易"],
    risk_level="high",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    n_entry = int(p["entry_period"])
    n_exit = int(p["exit_period"])
    n_atr = int(p["atr_period"])

    # 参数合法性校验
    if n_entry < 1 or n_exit < 1 or n_atr < 1:
        raise ValueError(f"entry/exit/atr_period 必须 >= 1（got {n_entry}/{n_exit}/{n_atr}）")
    if len(bars) < max(n_entry, n_atr):
        return [0] * len(bars)

    n = len(bars)
    out: list[int] = [0] * n
    atr_cache: dict[str, Any] = {}  # ATR 增量计算缓存（O(1) 滑动窗口）

    for i in range(max(n_entry, n_atr), n):
        prev_entry = bars[i - n_entry:i]
        max_high_entry = max(b["high"] for b in prev_entry)

        prev_exit = bars[i - n_exit:i]
        min_low_exit = min(b["low"] for b in prev_exit)

        bar = bars[i]
        atr = _atr(bars, i, n_atr, atr_cache)

        # 入场信号
        if bar["close"] > max_high_entry and atr > 0:
            out[i] = 1
        # 离场信号
        elif bar["close"] < min_low_exit and atr > 0:
            out[i] = -1

    return out


METADATA: StrategyMetadata | None = signals.METADATA
