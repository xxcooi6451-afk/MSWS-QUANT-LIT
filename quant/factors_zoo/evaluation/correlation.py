"""因子相关性分析模块。

提供因子面板间的相关性矩阵计算、高相关对检测、存储因子相关性分析。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from quant.data.factor_store import list_factors, load_factor


@dataclass(frozen=True)
class CorrelationResult:
    """相关性分析结果。"""
    factor_names: list[str]
    matrix: list[list[float]]
    high_correlation_pairs: list[dict[str, object]]
    max_abs_correlation: float


def compute_correlation_matrix(
    factor_panels: dict[str, pd.DataFrame],
    method: Literal["pearson", "spearman"] = "pearson",
    threshold: float = 0.9,
) -> CorrelationResult:
    """计算因子面板间的两两相关性矩阵。

    Args:
        factor_panels: {factor_name: DataFrame(index=date, columns=symbol)}
        method: 相关系数方法
        threshold: 高相关阈值，超过此值记入 high_correlation_pairs

    Returns:
        CorrelationResult 包含矩阵和高相关对
    """
    if not factor_panels:
        return CorrelationResult([], [], [], 0.0)

    factor_names = list(factor_panels.keys())
    n = len(factor_names)

    # 对齐所有面板的 index 和 columns
    all_dates = set()
    all_symbols = set()
    for panel in factor_panels.values():
        all_dates.update(panel.index)
        all_symbols.update(panel.columns)

    all_dates = sorted(all_dates)
    all_symbols = sorted(all_symbols)

    # 重索引并拉平
    aligned = {}
    for name, panel in factor_panels.items():
        panel_aligned = panel.reindex(index=all_dates, columns=all_symbols)
        aligned[name] = panel_aligned.values.ravel()

    # 计算相关性矩阵
    data_matrix = np.column_stack([aligned[name] for name in factor_names])
    # 处理 NaN
    valid_mask = ~np.isnan(data_matrix).any(axis=1)
    if valid_mask.sum() < 2:
        # 数据不足
        matrix = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        return CorrelationResult(factor_names, matrix, [], 0.0)

    clean_data = data_matrix[valid_mask]
    if method == "spearman":
        # Spearman: 先秩再相关
        ranked = np.apply_along_axis(lambda x: pd.Series(x).rank(), 0, clean_data)
        corr_matrix = np.corrcoef(ranked, rowvar=False)
    else:
        corr_matrix = np.corrcoef(clean_data, rowvar=False)

    # 转为列表
    matrix = corr_matrix.tolist()

    # 找高相关对
    high_pairs = []
    max_abs_corr = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            corr = corr_matrix[i, j]
            abs_corr = abs(corr)
            if abs_corr > max_abs_corr:
                max_abs_corr = abs_corr
            if abs_corr >= threshold:
                high_pairs.append({
                    "factor_1": factor_names[i],
                    "factor_2": factor_names[j],
                    "correlation": float(corr),
                })

    return CorrelationResult(
        factor_names=factor_names,
        matrix=matrix,
        high_correlation_pairs=high_pairs,
        max_abs_correlation=float(max_abs_corr),
    )


def compute_stored_factor_correlation(
    root: str | None = None,
    zoo: str | None = None,
    method: Literal["pearson", "spearman"] = "pearson",
    threshold: float = 0.9,
) -> dict[str, object]:
    """计算存储中因子的相关性。

    Args:
        root: 因子存储根目录
        zoo: 只分析特定 zoo，None 表示全部
        method: 相关系数方法
        threshold: 高相关阈值

    Returns:
        字典包含 ok, count, factor_names, matrix, high_correlation_pairs, max_abs_correlation
    """
    try:
        records = list_factors(root=root)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    if zoo:
        records = [r for r in records if r.zoo == zoo]

    if not records:
        return {
            "ok": True,
            "count": 0,
            "factor_names": [],
            "matrix": [],
            "high_correlation_pairs": [],
            "max_abs_correlation": 0.0,
        }

    # 加载所有因子面板
    panels = {}
    for rec in records:
        try:
            panel = load_factor(rec.zoo, rec.id, root=root)
            key = f"{rec.zoo}/{rec.id}"
            panels[key] = panel
        except Exception:
            continue

    if not panels:
        return {"ok": True, "count": 0, "factor_names": [], "matrix": [], "high_correlation_pairs": [], "max_abs_correlation": 0.0}

    result = compute_correlation_matrix(panels, method=method, threshold=threshold)

    return {
        "ok": True,
        "count": len(panels),
        "factor_names": result.factor_names,
        "matrix": result.matrix,
        "high_correlation_pairs": result.high_correlation_pairs,
        "max_abs_correlation": result.max_abs_correlation,
    }
