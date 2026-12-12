"""EMA 色带排列策略 — 多均线同向开仓、排列破坏平仓。

规则：
  - 快 > 中 > 慢 且收盘站上快线 → 买入
  - 快 < 中 < 慢 或收盘跌破慢线 → 卖出

参数：
  fast / mid / slow: EMA 周期（默认 8/21/55）
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class EmaRibbonParams(TypedDict, total=False):
    fast: int
    mid: int
    slow: int


DEFAULT_PARAMS: dict[str, int] = {"fast": 8, "mid": 21, "slow": 55}
PARAM_RANGES: dict[str, dict[str, int]] = {
    "fast": {"min": 2, "max": 30, "step": 1, "default": 8},
    "mid": {"min": 5, "max": 60, "step": 1, "default": 21},
    "slow": {"min": 20, "max": 200, "step": 1, "default": 55},
}


def _ema(values: list[float], period: int) -> list[float]:
    n = len(values)
    out = [0.0] * n
    if n == 0 or period < 1:
        return out
    alpha = 2.0 / (period + 1)
    out[0] = values[0]
    for i in range(1, n):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


@strategy(
    category="trend",
    name="EMA 色带",
    name_en="EMA Ribbon",
    description="多 EMA 多头排列开仓，排列破坏或跌破慢线平仓",
    suitable=["趋势市", "中长线跟踪"],
    avoid=["剧烈震荡", "均线缠绕期"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    fast_n, mid_n, slow_n = int(p["fast"]), int(p["mid"]), int(p["slow"])
    if not (1 <= fast_n < mid_n < slow_n):
        raise ValueError(
            f"需要 1 <= fast < mid < slow（got {fast_n}/{mid_n}/{slow_n}）"
        )
    n = len(bars)
    if n == 0:
        return []
    closes = [float(b["close"]) for b in bars]
    fast = _ema(closes, fast_n)
    mid = _ema(closes, mid_n)
    slow = _ema(closes, slow_n)
    out = [0] * n
    for i in range(slow_n, n):
        bull = fast[i] > mid[i] > slow[i] and closes[i] >= fast[i]
        bear = fast[i] < mid[i] < slow[i] or closes[i] < slow[i]
        if bull:
            out[i] = 1
        elif bear:
            out[i] = -1
    return out


METADATA: StrategyMetadata | None = signals.METADATA
