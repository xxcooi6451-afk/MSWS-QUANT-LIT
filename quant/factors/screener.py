"""P2 Task5：多因子打分 → 横截面排名 → top-N targets（纯库函数，零网络）。

提供三个无副作用、无 I/O 的函数：
  - zscore              单序列标准化（std<=0 时返回全零）
  - rank_scores         多因子横截面合成 → [(sid, score), ...] 降序
  - targets_from_ranking 前 top_n 等权买入 → {sid: 目标股数}
"""
from __future__ import annotations

import math

from quant.exceptions import ConfigurationError

# 类型别名（保持接口契约清晰）
FactorValues = dict[str, dict[str, float]]          # {factor: {sid: value}}
Ranked = list[tuple[str, float]]                     # [(sid, score), ...]
Targets = dict[str, int]                             # {sid: 股数}


def zscore(xs: list[float]) -> list[float]:
    """单点序列 z-score 标准化；std=0（单点/恒值）时返回全零（不抛错）。"""
    n = len(xs)
    if n == 0:
        return []
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / n
    if var <= 0:
        return [0.0] * n
    std = math.sqrt(var)
    return [(x - mean) / std for x in xs]


def _rank01(values: dict[str, float]) -> dict[str, float]:
    """横截面升序 → 百分位名次 [0,1]（数值越大名次越高）。"""
    sids = sorted(values, key=lambda s: values[s])
    n = len(sids)
    if n <= 1:
        return dict.fromkeys(sids, 0.0)
    return {s: i / (n - 1) for i, s in enumerate(sids)}


def rank_scores(factor_values: FactorValues,
                weights: dict[str, float] | None = None) -> Ranked:
    """多因子横截面打分 → [(sid, score), ...] 降序。

    每个因子内对存在的 sid 作横截面百分位名次（[0,1]）归一；
    weights 提供时加权合成，默认等权；求和得综合分，按分数降序返回。
    只保留各因子 sid 的交集，交集外的 sid 一律剔除（不补值，防数据幻觉）。
    """
    factor_names = list(factor_values.keys())
    if not factor_names:
        return []

    common: set[str] = set(factor_values[factor_names[0]])
    for f in factor_names[1:]:
        common &= set(factor_values[f])
    common_sorted = sorted(common)
    if not common_sorted:
        return []

    w = weights if weights is not None else {}
    total: dict[str, float] = dict.fromkeys(common_sorted, 0.0)
    for f in factor_names:
        scaled = _rank01({sid: factor_values[f][sid] for sid in common_sorted})
        wf = w.get(f, 1.0)
        for sid in common_sorted:
            total[sid] += wf * scaled[sid]

    return sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))


def targets_from_ranking(ranked: Ranked, prices: dict[str, float], cash: float,
                         top_n: int, lot_size: int = 100) -> Targets:
    """前 top_n 名等权买入（单期目标股数）。

    每标的资金份额 = cash / 参与标的总数（top_n 大于现存标的时只买现存）；
    股数 = floor(份额 / price / lot_size) * lot_size（向下取整到手），
    必须能被 lot_size 整除。
    """
    if lot_size < 1:
        raise ConfigurationError("lot_size 必须 >= 1")
    if cash < 0:
        raise ConfigurationError("cash 不允许为负")
    selected = [sid for sid, _ in ranked[:top_n]]
    if not selected:
        return {}
    share = cash / len(selected)
    targets: Targets = {}
    for sid in selected:
        lots = math.floor(share / prices[sid] / lot_size)
        targets[sid] = int(lots) * lot_size
    return targets
