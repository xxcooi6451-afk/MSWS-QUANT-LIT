"""Z-Score 均值回归 — 价格相对均线偏离超阈后回归。

规则：
  - z = (close - MA) / std
  - z < -entry → 买入；z > +entry → 卖出
  - |z| < exit 时不反向加仓（仅在穿越阈值时发信号）

参数：
  period: 窗口（默认 20）
  entry_z: 开仓阈值（默认 2.0）
  exit_z:  平仓阈值（默认 0.5）
"""
from __future__ import annotations

from math import sqrt
from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class ZScoreParams(TypedDict, total=False):
    period: int
    entry_z: float
    exit_z: float


DEFAULT_PARAMS: dict[str, int | float] = {"period": 20, "entry_z": 2.0, "exit_z": 0.5}
PARAM_RANGES: dict[str, dict[str, int | float]] = {
    "period": {"min": 5, "max": 120, "step": 1, "default": 20},
    "entry_z": {"min": 1.0, "max": 4.0, "step": 0.1, "default": 2.0},
    "exit_z": {"min": 0.0, "max": 2.0, "step": 0.1, "default": 0.5},
}


@strategy(
    category="mean_reversion",
    name="Z-Score 回归",
    name_en="Z-Score Reversion",
    description="收盘价相对均线的 z-score 超阈买入/卖出，回归中性区平仓",
    suitable=["震荡市", "均值回归品种"],
    avoid=["单边强趋势"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    period = int(p["period"])
    entry_z = float(p["entry_z"])
    exit_z = float(p["exit_z"])
    if period < 2:
        raise ValueError(f"period 必须 >= 2（got {period}）")
    if entry_z <= exit_z:
        raise ValueError(f"entry_z 必须 > exit_z（got {entry_z}/{exit_z}）")

    n = len(bars)
    if n == 0:
        return []
    out = [0] * n
    closes = [float(b["close"]) for b in bars]
    pos = 0
    for i in range(period - 1, n):
        window = closes[i - period + 1:i + 1]
        mean = sum(window) / period
        var = sum((x - mean) ** 2 for x in window) / period
        std = sqrt(var) if var > 0 else 0.0
        if std <= 0:
            continue
        z = (closes[i] - mean) / std
        if pos <= 0 and z <= -entry_z:
            out[i] = 1
            pos = 1
        elif pos >= 0 and z >= entry_z:
            out[i] = -1
            pos = -1
        elif pos > 0 and z >= -exit_z:
            out[i] = -1
            pos = 0
        elif pos < 0 and z <= exit_z:
            out[i] = 1
            pos = 0
    return out


METADATA: StrategyMetadata | None = signals.METADATA
