"""交易特征提取（对标 abu 主裁的跳空 / 价格 / 波动特征）。

全部为纯函数：输入 K 线序列与决策点下标，输出特征字典。
历史不足时给出中性值并把 ``warmup`` 置 1，交由裁判层决定是否使用。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FeatureConfig:
    """特征窗口配置。"""

    price_rank_windows: tuple[int, ...] = (20, 60)
    vol_windows: tuple[int, ...] = (5, 20)
    ret_windows: tuple[int, ...] = (5, 20)
    gap_lookback: int = 60
    gap_threshold: float = 0.01


DEFAULT_FEATURE_CONFIG = FeatureConfig()


def _closes(bars: Sequence[Mapping[str, Any]]) -> list[float]:
    return [float(b["close"]) for b in bars]


def _price_rank(bars: Sequence[Mapping[str, Any]], index: int, window: int) -> float:
    if index + 1 < window:
        return 0.5
    window_slice = _closes(bars[index - window + 1:index + 1])
    current = window_slice[-1]
    below = sum(1 for value in window_slice if value <= current)
    return below / len(window_slice)


def _volatility(bars: Sequence[Mapping[str, Any]], index: int, window: int) -> float:
    if index < window:
        return 0.0
    closes = _closes(bars[index - window:index + 1])
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return math.sqrt(var)


def _return(bars: Sequence[Mapping[str, Any]], index: int, window: int) -> float:
    if index < window:
        return 0.0
    prev = float(bars[index - window]["close"])
    if prev <= 0:
        return 0.0
    return float(bars[index]["close"]) / prev - 1.0


def _gap_features(bars: Sequence[Mapping[str, Any]], index: int,
                  config: FeatureConfig) -> dict[str, float]:
    """距最近上/下跳空的间隔与能量（abu ``AbuUmpMainJump`` 特征）。"""
    up_days = float(config.gap_lookback)
    down_days = float(config.gap_lookback)
    up_power = 0.0
    down_power = 0.0

    start = max(1, index - config.gap_lookback + 1)
    for i in range(index, start - 1, -1):
        prev_close = float(bars[i - 1]["close"])
        if prev_close <= 0:
            continue
        gap = float(bars[i]["open"]) / prev_close - 1.0
        if gap > config.gap_threshold and up_days == config.gap_lookback:
            up_days = float(index - i)
            up_power = gap
        elif gap < -config.gap_threshold and down_days == config.gap_lookback:
            down_days = float(index - i)
            down_power = gap
    return {
        "gap_up_days": up_days,
        "gap_up_power": up_power,
        "gap_down_days": down_days,
        "gap_down_power": down_power,
    }


def extract_features(bars: Sequence[Mapping[str, Any]], index: int,
                     config: FeatureConfig | None = None) -> dict[str, float]:
    """提取决策点 ``index`` 的特征向量。"""
    cfg = config or DEFAULT_FEATURE_CONFIG
    if index < 0 or index >= len(bars):
        raise IndexError(f"决策点 {index} 超出 bars 范围（0..{len(bars) - 1}）")

    features: dict[str, float] = {
        "bars_seen": float(index + 1),
        "close": float(bars[index]["close"]),
    }
    for window in cfg.price_rank_windows:
        features[f"price_rank_{window}"] = _price_rank(bars, index, window)
    for window in cfg.vol_windows:
        features[f"vol_{window}"] = _volatility(bars, index, window)
    for window in cfg.ret_windows:
        features[f"ret_{window}"] = _return(bars, index, window)
    features.update(_gap_features(bars, index, cfg))

    longest = max(
        list(cfg.price_rank_windows) + list(cfg.vol_windows) + list(cfg.ret_windows)
    )
    features["warmup"] = 1.0 if index + 1 < longest else 0.0
    return features


def feature_names(config: FeatureConfig | None = None) -> list[str]:
    """特征列名（顺序稳定，供模型训练与持久化对齐）。"""
    cfg = config or DEFAULT_FEATURE_CONFIG
    sample = extract_features(
        [{"open": 1.0, "close": 1.0, "high": 1.0, "low": 1.0}] * 300, 299, cfg
    )
    return sorted(sample)
