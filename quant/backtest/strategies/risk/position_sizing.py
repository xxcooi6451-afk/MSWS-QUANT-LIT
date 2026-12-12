"""凯利公式仓位管理（Kelly Criterion）。

公式：f* = W - L/R = W - (1-W)/R
  其中 W = 胜率, R = 盈亏比, L = 1 - W

实际使用：
  - 满仓凯利通常过于激进（容易爆仓）
  - 业界惯例：1/4 凯利（fraction=0.25）或半凯利

参数：
  win_rate: 历史胜率（0~1）
  avg_win:  平均盈利比例（如 0.10 = 10%）
  avg_loss: 平均亏损比例（如 0.05 = 5%，取绝对值）
  fraction: 凯利分数（1.0=满仓，0.5=半凯利，默认 0.25）

输出：建议仓位比例（0~1）

适用场景：所有策略的仓位调节
不适用：  无明确胜率统计的策略
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, make_default_metadata


class KellyParams(TypedDict, total=False):
    win_rate: float
    avg_win: float
    avg_loss: float
    fraction: float


DEFAULT_PARAMS: dict[str, float] = {"win_rate": 0.55, "avg_win": 0.10, "avg_loss": 0.05, "fraction": 0.25}
METADATA: StrategyMetadata = make_default_metadata(
    category="risk",
    name="凯利仓位",
    name_en="Kelly Criterion",
    description="根据胜率和盈亏比计算最优仓位比例",
    suitable=["有明确胜率统计的策略"],
    avoid=["胜率不稳定的策略"],
    risk_level="medium",
)


def position_size(params: dict[str, Any] | None = None) -> float:
    """计算建议仓位比例。

    Returns:
        0~1 之间的浮点数（建议占总资金的比例）

    Examples:
        win_rate=0.6, avg_win=0.15, avg_loss=0.05:
        R = 3, kelly = 0.6 - 0.4/3 ≈ 0.467
        1/4 凯利 → 0.117（约 12% 仓位）
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    w = float(p["win_rate"])
    win_amt = float(p["avg_win"])
    loss_amt = float(p["avg_loss"])
    fraction = float(p["fraction"])

    if not 0 < w < 1:
        raise ValueError("胜率必须在 (0, 1) 之间")
    if win_amt <= 0 or loss_amt <= 0:
        raise ValueError("盈亏金额必须 > 0")

    r = win_amt / loss_amt            # 盈亏比
    kelly = w - (1 - w) / r           # 满仓凯利

    adjusted = max(0.0, kelly * fraction)
    return min(1.0, adjusted)         # 截断到 [0, 1]


def apply_to_signals(_bars: list[dict[str, float]], signals_in: list[int],
                     params: dict[str, Any] | None = None) -> list[int]:
    """根据凯利仓位调整信号强度（不直接调仓位，而是给出 0/1/2 强度标记）。

    Returns:
        信号列表：0=无信号，1=正常买入，2=加仓买入，-1=卖出
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    pos_size = position_size(p)
    out = []
    for s in signals_in:
        if s == 1:
            out.append(2 if pos_size > 0.5 else 1)
        elif s == -1:
            out.append(-1)
        else:
            out.append(0)
    return out


def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """Apply position sizing to raw signals supplied through ``params['signals']``."""
    effective_params = {**DEFAULT_PARAMS, **(params or {})}
    raw_signals = effective_params.get("signals", [0] * len(bars))
    return apply_to_signals(bars, [int(signal) for signal in raw_signals], effective_params)


signals.METADATA = METADATA  # type: ignore[attr-defined]
