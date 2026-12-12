"""布林带收口策略（均值回归 + 趋势启动）。

规则：
  - 计算布林带（中轨=N 日均线，上下轨=中轨 ± K × 标准差）
  - 当带宽（BANDWIDTH）创近期新低 → 标记为"收口"（横盘整理）
  - 收口后：突破上轨 → 买入 / 跌破下轨 → 卖出

参数：
  period:           布林带均线周期（默认 20）
  k:                标准差倍数（默认 2.0）
  squeeze_lookback: 收口检测窗口（默认 60）

适用场景：横盘整理后的方向选择
不适用：  趋势明确的单边市
"""
from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .._base import StrategyMetadata, strategy


class BollSqueezeParams(TypedDict, total=False):
    period: int
    k: float
    squeeze_lookback: int


DEFAULT_PARAMS = {"period": 20, "k": 2.0, "squeeze_lookback": 60}
PARAM_RANGES = {
    "period":           {"min": 10, "max": 60, "step": 1, "default": 20},
    "k":                {"min": 1.0, "max": 3.0, "step": 0.1, "default": 2.0},
    "squeeze_lookback": {"min": 20, "max": 120, "step": 5, "default": 60},
}


def _rolling_lower_quartile(values: pd.Series, n: int) -> pd.Series:
    """Return the nearest-rank lower quartile of each complete n-bar window."""
    if n < 1:
        raise ValueError(f"rolling lower quartile window must be >= 1, got {n}")

    array = values.to_numpy(dtype=np.float64, na_value=np.nan)
    rows = len(array)
    result = np.full(rows, np.nan)
    if rows < n:
        return pd.Series(result, index=values.index, name=values.name)

    windows = sliding_window_view(array, window_shape=n)
    lower = np.partition(windows, n // 4, axis=1)[:, n // 4]
    lower[(~np.isnan(windows)).sum(axis=1) < n] = np.nan
    result[n - 1 :] = lower
    return pd.Series(result, index=values.index, name=values.name)


@strategy(
    category="mean_reversion",
    name="布林带收口",
    name_en="Bollinger Band Squeeze",
    description="布林带收口后突破上轨买入/跌破下轨卖出",
    suitable=["横盘整理后", "方向选择前夜"],
    avoid=["趋势明确的单边市", "高波动率的中小盘"],
    risk_level="medium",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    n = int(p["period"])
    k = float(p["k"])
    bw_n = int(p["squeeze_lookback"])

    closes = [b["close"] for b in bars]
    total = len(closes)
    out = [0] * total

    if total < n + bw_n:
        return out

    # 增量计算布林带，避免重复遍历完整窗口。
    sum_window = closes[0] if closes else 0.0
    sum_sq_window = closes[0] * closes[0]
    mids, uppers, lowers, bandwidths = [closes[0]], [closes[0]], [closes[0]], [0.0]

    for i in range(1, total):
        if i + 1 < n:
            sum_window += closes[i]
            sum_sq_window += closes[i] * closes[i]
            mids.append(closes[i])
            uppers.append(closes[i])
            lowers.append(closes[i])
            bandwidths.append(0.0)
            continue
        if i + 1 == n:
            sum_window += closes[i]
            sum_sq_window += closes[i] * closes[i]
        else:
            old = closes[i - n]
            sum_window += closes[i] - old
            sum_sq_window += closes[i] * closes[i] - old * old

        m = sum_window / n
        variance = max((sum_sq_window / n) - m * m, 0.0)
        std = variance ** 0.5
        mids.append(m)
        uppers.append(m + k * std)
        lowers.append(m - k * std)
        bandwidths.append((k * std * 2) / abs(m) if abs(m) > 1e-8 else 0.0)

    # 锚定在 i 的滚动窗口，避免把序列末尾阈值泄漏给历史信号。
    threshold_series = _rolling_lower_quartile(pd.Series(bandwidths), bw_n)

    for i in range(max(n, bw_n), total):
        threshold = threshold_series.iloc[i]
        if pd.isna(threshold):
            continue
        if bandwidths[i] > threshold:
            continue
        if closes[i] > uppers[i]:
            out[i] = 1
        elif closes[i] < lowers[i]:
            out[i] = -1

    return out


METADATA: StrategyMetadata | None = signals.METADATA
