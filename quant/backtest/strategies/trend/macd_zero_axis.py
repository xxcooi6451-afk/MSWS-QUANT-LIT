"""MACD 零轴战法 — 趋势跟踪。

规则：
  - DIF 由负转正（零轴下方金叉）→ 买入（必须在零轴下方穿越才有效）
  - DIF 由正转负（零轴上方死叉）→ 卖出
  - 非零轴穿越（DIF 同侧的金叉/死叉）→ 忽略（保守版）

参数：
  fast_period:   快线 EMA 周期（默认 12）
  slow_period:   慢线 EMA 周期（默认 26）
  signal_period: DEA 平滑周期（默认 9）

适用场景：明确的中期趋势，零轴穿越代表趋势反转
不适用：  短线震荡、频繁波动

与 macd 策略（纯金叉死叉）的区别：
  - 标准 MACD：DIF 任意上穿/下穿 DEA
  - 零轴战法：DIF 必须穿越零轴才有效，过滤掉中继震荡
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class MacdZeroAxisParams(TypedDict, total=False):
    fast_period: int
    slow_period: int
    signal_period: int


DEFAULT_PARAMS: dict[str, int] = {"fast_period": 12, "slow_period": 26, "signal_period": 9}
PARAM_RANGES: dict[str, dict[str, int]] = {
    "fast_period":   {"min": 5,  "max": 30, "step": 1, "default": 12},
    "slow_period":   {"min": 15, "max": 60, "step": 1, "default": 26},
    "signal_period": {"min": 3,  "max": 20, "step": 1, "default": 9},
}


@strategy(
    category="trend",
    name="MACD 零轴战法",
    name_en="MACD Zero-Axis Cross",
    description="DIF 在零轴下方金叉买入 / 在零轴上方死叉卖出，过滤中继震荡",
    suitable=["明确的中期趋势", "趋势反转初期"],
    avoid=["横盘整理", "短线震荡"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """MACD 零轴战法信号生成。"""
    p = {**DEFAULT_PARAMS, **(params or {})}
    fast_n = int(p["fast_period"])
    slow_n = int(p["slow_period"])
    sig_n = int(p["signal_period"])

    if fast_n >= slow_n:
        raise ValueError("快线周期必须小于慢线周期")

    closes = [b["close"] for b in bars]
    n = len(closes)
    if n == 0:
        return []
    out = [0] * n

    # ── EMA 计算（增量式） ─────────────────────────────────────────────
    k_fast = 2.0 / (fast_n + 1)
    k_slow = 2.0 / (slow_n + 1)
    k_sig = 2.0 / (sig_n + 1)

    ema_fast = [closes[0]]
    ema_slow = [closes[0]]
    for i in range(1, n):
        ema_fast.append(closes[i] * k_fast + ema_fast[-1] * (1 - k_fast))
        ema_slow.append(closes[i] * k_slow + ema_slow[-1] * (1 - k_slow))

    dif = [f - s for f, s in zip(ema_fast, ema_slow, strict=False)]
    dea = [dif[0]]
    for i in range(1, n):
        dea.append(dif[i] * k_sig + dea[-1] * (1 - k_sig))

    # ── 信号生成：零轴穿越 ─────────────────────────────────────────────
    out = [0] * n
    for i in range(1, n):
        # 金叉：DIF 上穿 DEA，且穿越前 DIF 在零轴下方
        if dif[i - 1] < dea[i - 1] and dif[i] >= dea[i] and dif[i - 1] < 0:
            out[i] = 1
        # 死叉：DIF 下穿 DEA，且穿越前 DIF 在零轴上方
        elif dif[i - 1] > dea[i - 1] and dif[i] <= dea[i] and dif[i - 1] > 0:
            out[i] = -1

    return out


METADATA: StrategyMetadata | None = signals.METADATA
