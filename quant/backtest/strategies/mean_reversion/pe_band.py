"""PE 估值带策略 — 基于滚动 PE 均值 ± k·std 的低估/高估回归。

规则：
  - 计算 N 日滚动 PE 均值与标准差
  - 上轨 = mean + k·std，下轨 = mean − k·std
  - PE < 下轨 → 买入（低估，均值回归看涨）
  - PE > 上轨 → 卖出（高估，均值回归看跌）
  - 其余持有

数据约定：bar 自带 `pe` 键（调用方提供，PE TTM 归一口径）。
缺失 `pe` 键 → ValueError（防幻觉，不静默、不补值）。

参数：
  period: PE 滚动窗口（默认 20）
  k:      标准差倍数（默认 1.0）

适用场景：估值回归、价值轮动
不适用：  基本面恶化导致的持续性低估值（PE 陷阱）
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class PeBandParams(TypedDict, total=False):
    period: int
    k: float


DEFAULT_PARAMS: dict[str, int | float] = {"period": 20, "k": 1.0}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "period": {"min": 5,  "max": 60,  "step": 1,  "default": 20},
    "k":      {"min": 0.5, "max": 2.5, "step": 0.1, "default": 1.0},
}


def _extract_pe(bars: list[dict[str, float]]) -> list[float]:
    """提取每根 bar 的 PE；任一 bar 缺 'pe' → ValueError。"""
    pes = []
    for i, bar in enumerate(bars):
        if "pe" not in bar:
            raise ValueError(f"bar[{i}] 缺少 'pe' 字段（pe_band 依赖调用方提供 PE）")
        pes.append(float(bar["pe"]))
    return pes


@strategy(
    category="mean_reversion",
    name="PE 估值带",
    name_en="PE Valuation Band",
    description="PE 低于滚动下轨买入、高于上轨卖出，估值均值回归",
    suitable=["估值回归", "价值轮动"],
    avoid=["基本面恶化的 PE 陷阱", "强趋势高估延续"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """生成 PE 估值带信号。

    Args:
        bars: K 线列表，每条必须含 'close' 与 'pe' 字段
        params: {"period": 20, "k": 1.0}

    Returns:
        信号列表：1=买入, -1=卖出, 0=持有
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    period = int(p["period"])
    k = float(p["k"])

    if period < 1:
        raise ValueError(f"period 必须 >= 1（got {period}）")
    if k < 0:
        raise ValueError(f"k 必须 >= 0（got {k}）")

    n = len(bars)
    if n == 0:
        return []
    pes = _extract_pe(bars)
    if n < period:
        return [0] * n

    out = [0] * n
    for i in range(period - 1, n):
        window = pes[i - period + 1:i + 1]
        mean = sum(window) / period
        var = sum((x - mean) ** 2 for x in window) / period
        std = var ** 0.5
        upper = mean + k * std
        lower = mean - k * std
        pe = pes[i]
        if pe < lower:
            out[i] = 1
        elif pe > upper:
            out[i] = -1
        else:
            out[i] = 0

    return out


METADATA: StrategyMetadata | None = signals.METADATA
