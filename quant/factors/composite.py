"""B2-b：factor 多因子组合策略（等权 + IC 加权）——纯库函数，零网络。

提供三个无副作用函数：
  - rank_ic            单因子横截面秩相关（Spearman）
  - ic_weights         IC 映射 → 类权重（归一，负 IC 保留符号）
  - composite_scores   多因子横截面综合分（等权 / 显式加权 / IC 加权）

等权/显式加权路径复用 `screener.rank_scores`；IC 加权先由 ic_weights 合成
权重再交给 rank_scores。交集语义与缺值传播沿用 screener：只保留各因子 sid
交集，不补值（防幻觉）。
"""
from __future__ import annotations

import math

FactorValues = dict[str, dict[str, float]]   # {factor: {sid: value}}
CrossSection = dict[str, float]              # {sid: value}
ICMap = dict[str, float]                     # {factor: IC}
Ranked = list[tuple[str, float]]             # [(sid, score), ...] 降序

from quant.factors.screener import rank_scores  # noqa: E402


def rank_ic(factor: CrossSection,
            forward_ret: CrossSection) -> float:
    """Spearman 秩相关：两横截面在 sid 交集上的秩相关。

    交集 n<2 或为空视为无信息，返回 0.0（不抛错、不补值）。
    """
    common = sorted(set(factor) & set(forward_ret))
    if len(common) < 2:
        return 0.0

    def rank_of(values: CrossSection) -> dict[str, int]:
        order = sorted(common, key=lambda s: values[s])
        return {s: r for r, s in enumerate(order)}

    rx = rank_of(factor)
    ry = rank_of(forward_ret)
    n = len(common)
    mx = (n - 1) / 2
    my = (n - 1) / 2
    num = sum((rx[s] - mx) * (ry[s] - my) for s in common)
    denom_x = sum((rx[s] - mx) ** 2 for s in common)
    denom_y = sum((ry[s] - my) ** 2 for s in common)
    denom = math.sqrt(denom_x * denom_y)
    if denom == 0:
        return 0.0
    return num / denom


def ic_weights(ic: ICMap) -> ICMap:
    """IC → 类权重：把各因子 IC 归一为权重向量。

    - 负 IC 保留符号（方向信号）。
    - 除以其绝对值和使 |sum| = 1（全 0 / 空 → 原样返回）。
    """
    if not ic:
        return {}
    total = sum(abs(v) for v in ic.values())
    if total == 0:
        return dict(ic)
    return {k: v / total for k, v in ic.items()}


def composite_scores(factor_values: FactorValues,
                     *,
                     weights: dict[str, float] | None = None,
                     ic: ICMap | None = None) -> Ranked:
    """多因子横截面综合分（降序）。

    - 等权：weights=None 且 ic=None → 各因子等权（复用 rank_scores）。
    - 显式加权：仅给 weights → 透传 rank_scores(weights)。
    - IC 加权：给 ic → 先 ic_weights(ic) 得权重再合成。
    - ic 与 weights 同时给定 → ValueError（口径冲突）。
    """
    if ic is not None and weights is not None:
        raise ValueError(
            "composite_scores: ic 与 weights 不能同时给定（口径冲突）")

    if ic is not None:
        weights = ic_weights(ic)

    return rank_scores(factor_values, weights)
