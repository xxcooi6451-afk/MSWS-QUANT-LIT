"""放量极值反转 — 异常放量后的衰竭反转。

规则：
  - 成交量 >= 均量 * volume_mult 视为放量高潮
  - 放量阳线后转为弱势（收阴或下影）→ 卖出
  - 放量阴线后转为强势（收阳）→ 买入
  - 缺少 volume 字段时返回全 0

参数：
  lookback: 均量窗口（默认 20）
  volume_mult: 放量倍数（默认 2.0）
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, strategy


class VolumeClimaxParams(TypedDict, total=False):
    lookback: int
    volume_mult: float


DEFAULT_PARAMS = {"lookback": 20, "volume_mult": 2.0}
PARAM_RANGES = {
    "lookback": {"min": 5, "max": 60, "step": 1, "default": 20},
    "volume_mult": {"min": 1.2, "max": 5.0, "step": 0.1, "default": 2.0},
}


@strategy(
    category="mean_reversion",
    name="放量高潮反转",
    name_en="Volume Climax Fade",
    description="异常放量后的短期反转：放量下跌后买、放量上涨后卖",
    suitable=["短线反转", "情绪高潮日"],
    avoid=["无成交量数据", "单边趋势加速"],
    risk_level="high",
)
def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    lookback = int(p["lookback"])
    mult = float(p["volume_mult"])
    if lookback < 1:
        raise ValueError(f"lookback 必须 >= 1（got {lookback}）")
    if mult <= 1.0:
        raise ValueError(f"volume_mult 必须 > 1（got {mult}）")

    n = len(bars)
    if n == 0:
        return []
    if any("volume" not in b for b in bars):
        return [0] * n
    if n < lookback + 2:
        return [0] * n

    out = [0] * n
    for i in range(lookback, n):
        avg_vol = sum(
            float(b.get("volume", 0))
            for b in bars[i - lookback:i]
        ) / lookback
        vol = float(bars[i].get("volume", 0))
        if avg_vol <= 0 or vol < avg_vol * mult:
            continue
        close = bars[i]["close"]
        open_ = bars[i]["open"]
        prev_close = bars[i - 1]["close"]
        # 因果信号：放量阴线视为抛售高潮 → 买入；放量阳线视为追高高潮 → 卖出
        if close < open_ and close < prev_close:
            out[i] = 1
        elif close > open_ and close > prev_close:
            out[i] = -1
    return out


METADATA: StrategyMetadata | None = signals.METADATA
