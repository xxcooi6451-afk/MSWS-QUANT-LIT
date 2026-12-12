"""KDJ 随机指标策略 — KDJ 金叉死叉作为买卖信号。

规则：
  - RSV = (C - LowN) / (HighN - LowN) * 100
  - K = 2/3 * K_prev + 1/3 * RSV
  - D = 2/3 * D_prev + 1/3 * K
  - J = 3K - 2D
  - K 上穿 D 且 J < 80 → 买入
  - K 下穿 D 且 J > 20 → 卖出

参数：
  n:         RSV 计算周期（默认 9）
  k_period:  K 均线周期（默认 3）
  d_period:  D 均线周期（默认 3）

适用场景：震荡行情中的区间买卖点
不适用：  单边趋势行情（KDJ 频繁交叉）

注：K、D 初始值设为 50。
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class KDJParams(TypedDict, total=False):
    n: int
    k_period: int
    d_period: int


DEFAULT_PARAMS: dict[str, int] = {"n": 9, "k_period": 3, "d_period": 3}
PARAM_RANGES: dict[str, dict[str, int]] = {
    "n":         {"min": 2,  "max": 60,  "step": 1, "default": 9},
    "k_period":  {"min": 1,  "max": 20,  "step": 1, "default": 3},
    "d_period":  {"min": 1,  "max": 20,  "step": 1, "default": 3},
}


def _compute_kdj(bars: list[dict[str, float]], n: int, _k_period: int, _d_period: int) -> list[tuple[float, float, float]]:
    """计算每根 bar 的 (K, D, J) 值列表。"""
    if len(bars) < n:
        return [(50.0, 50.0, 50.0)] * len(bars)

    n_total = len(bars)
    result: list[tuple[float, float, float]] = [(50.0, 50.0, 50.0)] * n

    for i in range(n - 1, n_total):
        # 计算 LowN 和 HighN
        window = bars[i - n + 1:i + 1]
        low_n = min(b["low"] for b in window)
        high_n = max(b["high"] for b in window)
        close = bars[i]["close"]

        # RSV
        rsv = 50.0 if high_n == low_n else (close - low_n) / (high_n - low_n) * 100

        # K、D 使用递推（初始值 50）
        if i == n - 1:
            k_prev = 50.0
            d_prev = 50.0
        else:
            k_prev, d_prev, _ = result[i - 1]

        k_curr = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * rsv
        d_curr = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_curr
        j_curr = 3.0 * k_curr - 2.0 * d_curr

        result.append((k_curr, d_curr, j_curr))

    return result


@strategy(
    category="trend",
    name="KDJ 随机指标",
    name_en="KDJ Stochastic",
    description="KDJ 金叉买入、死叉卖出，捕捉短线波动",
    suitable=["震荡行情", "短线交易"],
    avoid=["单边趋势", "KDJ 频繁交叉"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """生成 KDJ 买卖信号。

    Args:
        bars: K 线列表，每条至少含 'close'/'low'/'high' 字段
        params: {"n": 9, "k_period": 3, "d_period": 3}

    Returns:
        信号列表：1=买入, -1=卖出, 0=持有
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    n = int(p["n"])
    k_period = int(p["k_period"])
    d_period = int(p["d_period"])

    # 参数合法性校验
    if n < 1 or k_period < 1 or d_period < 1:
        raise ValueError(f"n/k_period/d_period 必须 >= 1（got {n}/{k_period}/{d_period}）")

    n_total = len(bars)
    if n_total == 0:
        return []
    if n_total < n + 2:
        return [0] * n_total

    out = [0] * n_total
    kdj_values = _compute_kdj(bars, n, k_period, d_period)

    for i in range(1, n_total):
        k_curr, d_curr, j_curr = kdj_values[i]
        k_prev, d_prev, _ = kdj_values[i - 1]

        # 金叉：K 上穿 D 且 J < 80
        if k_prev <= d_prev and k_curr > d_curr and j_curr < 80:
            out[i] = 1
        # 死叉：K 下穿 D 且 J > 20
        elif k_prev >= d_prev and k_curr < d_curr and j_curr > 20:
            out[i] = -1
        else:
            out[i] = 0

    return out


METADATA: StrategyMetadata | None = signals.METADATA
