"""因子合成与 IC 加权评分。

提供 Rank IC 计算、IC 权重归一化、多因子合成评分功能。
"""

from __future__ import annotations

import pandas as pd


def rank_ic(ranks: dict[str, float], forward_returns: dict[str, float]) -> float:
    """计算 Spearman Rank IC。

    Args:
        ranks: 因子排名字典 {symbol: rank}
        forward_returns: 未来收益字典 {symbol: return}

    Returns:
        Rank IC 值 [-1, 1]，交集不足 2 返回 0.0
    """
    common = set(ranks.keys()) & set(forward_returns.keys())
    if len(common) < 2:
        return 0.0

    r = [ranks[s] for s in common]
    f = [forward_returns[s] for s in common]

    # Spearman 秩相关
    r_ranks = pd.Series(r).rank()
    f_ranks = pd.Series(f).rank()
    return float(r_ranks.corr(f_ranks, method="spearman"))


def ic_weights(ic_dict: dict[str, float]) -> dict[str, float]:
    """将 IC 值归一化为权重，保留符号。

    Args:
        ic_dict: {factor_name: ic_value}

    Returns:
        权重字典，和为 1（绝对值和归一化），保留正负号
    """
    if not ic_dict:
        return {}

    # 处理全零情况
    if all(v == 0.0 for v in ic_dict.values()):
        return ic_dict.copy()

    # 绝对值求和归一化，保留符号
    abs_sum = sum(abs(v) for v in ic_dict.values())
    if abs_sum == 0:
        return dict.fromkeys(ic_dict, 0.0)

    return {k: v / abs_sum for k, v in ic_dict.items()}


def composite_scores(
    factor_values: dict[str, dict[str, float]],
    weights: dict[str, float] | None = None,
    ic: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    """多因子合成评分。

    支持三种模式：
    1. 等权：weights=None, ic=None
    2. 显式权重：weights={...}
    3. IC 加权：ic={...} 自动归一化

    Args:
        factor_values: {factor_name: {symbol: value}}
        weights: 显式权重 {factor_name: weight}
        ic: IC 值 {factor_name: ic}，自动转为权重

    Returns:
        [(symbol, score), ...] 按 score 降序排列

    Raises:
        ValueError: weights 和 ic 同时提供时冲突
    """
    if weights is not None and ic is not None:
        raise ValueError("不能同时指定 weights 和 ic，请二选一")

    if not factor_values:
        return []

    # 确定权重
    if ic is not None:
        weights = ic_weights(ic)
    elif weights is None:
        # 等权
        weights = dict.fromkeys(factor_values, 1.0)
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

    # 计算所有 symbol 的交集
    all_symbols = set.intersection(*[set(fv.keys()) for fv in factor_values.values()])
    if not all_symbols:
        return []

    # 加权合成
    scores = {}
    for symbol in all_symbols:
        total = 0.0
        for fname, fvals in factor_values.items():
            w = weights.get(fname, 0.0)
            total += w * fvals.get(symbol, 0.0)
        scores[symbol] = total

    # 按分数降序返回
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def rank_scores(factor_values: dict[str, dict[str, float]]) -> list[tuple[str, float]]:
    """基于排名的等权合成（兼容旧接口）。

    对每个因子先转秩，再等权平均。

    Args:
        factor_values: {factor_name: {symbol: value}}

    Returns:
        [(symbol, avg_rank_score), ...] 降序
    """
    if not factor_values:
        return []

    all_symbols = set.intersection(*[set(fv.keys()) for fv in factor_values.values()])
    if not all_symbols:
        return []

    n_factors = len(factor_values)
    rank_sums = dict.fromkeys(all_symbols, 0.0)

    for fvals in factor_values.values():
        # 只取交集内的
        sub = {s: fvals[s] for s in all_symbols}
        ranks = pd.Series(sub).rank()
        for s in all_symbols:
            rank_sums[s] += ranks[s]

    avg_ranks = {s: rank_sums[s] / n_factors for s in all_symbols}
    return sorted(avg_ranks.items(), key=lambda x: x[1], reverse=True)
