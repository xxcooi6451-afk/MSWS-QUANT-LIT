"""因子拥挤度分析
实现：
- 因子重叠度分析
- 拥挤度评分
- 流动性风险评估
- 拥挤度动态监测"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class CrowdingConfig:
    """拥挤度配置"""

    # 对比因子集
    peer_factor_names: list[str] | None = None

    # 相关性阈值
    overlap_threshold: float = 0.7
    high_overlap_threshold: float = 0.9

    # 窗口
    lookback_window: int = 60
    min_periods: int = 20

    # 拥挤度度量
    method: str = "correlation"  # "correlation", "cosine", "rank_overlap"

    # 权重
    weight_by_icir: bool = True
    weight_by_aum: bool = False


@dataclass
class OverlapResult:
    """重叠度结果"""

    factor_a: str
    factor_b: str
    correlation: float
    rank_overlap: float
    cosine_similarity: float
    is_high_overlap: bool
    overlap_type: str  # "low", "medium", "high", "extreme"


@dataclass
class CrowdingScore:
    """单因子拥挤度评分"""

    factor_name: str
    avg_correlation: float
    max_correlation: float
    high_overlap_count: int
    crowding_score: float  # 0-100，越高越拥挤
    crowding_level: str  # "low", "medium", "high", "extreme"
    top_overlaps: list[tuple[str, float]]  # top 5 重叠因子
    weighted_score: float = 0.0


@dataclass
class CrowdingResult:
    """拥挤度分析结果"""

    target_factor: str
    peer_factors: list[str]

    # 整体拥挤度
    overall_crowding_score: float
    crowding_level: str

    # 详细重叠
    overlaps: list[OverlapResult]

    # 单因子评分
    factor_scores: list[CrowdingScore]

    # 拥挤度动态
    crowding_trend: pd.Series | None = None
    crowding_volatility: float = 0.0

    # 风险提示
    risk_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_factor": self.target_factor,
            "peer_factors": self.peer_factors,
            "overall_crowding_score": self.overall_crowding_score,
            "crowding_level": self.crowding_level,
            "overlaps": [
                {
                    "factor_a": o.factor_a,
                    "factor_b": o.factor_b,
                    "correlation": o.correlation,
                    "rank_overlap": o.rank_overlap,
                    "cosine_similarity": o.cosine_similarity,
                    "is_high_overlap": o.is_high_overlap,
                    "overlap_type": o.overlap_type,
                }
                for o in self.overlaps
            ],
            "factor_scores": [
                {
                    "factor_name": s.factor_name,
                    "avg_correlation": s.avg_correlation,
                    "max_correlation": s.max_correlation,
                    "high_overlap_count": s.high_overlap_count,
                    "crowding_score": s.crowding_score,
                    "crowding_level": s.crowding_level,
                    "top_overlaps": s.top_overlaps,
                    "weighted_score": s.weighted_score,
                }
                for s in self.factor_scores
            ],
            "crowding_trend": self.crowding_trend.to_dict()
            if self.crowding_trend is not None
            else None,
            "crowding_volatility": self.crowding_volatility,
            "risk_warnings": self.risk_warnings,
        }


def _calculate_peer_overlaps(
    factor_panel: pd.DataFrame,
    target_factor: str,
    target_series: pd.Series,
    peer_factors: list[str],
    config: CrowdingConfig,
) -> list[OverlapResult]:
    overlaps = []
    for peer in peer_factors:
        peer_series = factor_panel[peer].dropna()
        common_dates = target_series.index.intersection(peer_series.index)
        if len(common_dates) < config.min_periods:
            continue

        t_vals = target_series[common_dates]
        p_vals = peer_series[common_dates]
        corr = t_vals.corr(p_vals, method="spearman")
        if np.isnan(corr):
            continue

        t_rank = t_vals.rank()
        p_rank = p_vals.rank()
        rank_overlap = 1 - (t_rank - p_rank).abs().mean() / len(t_rank)
        t_norm = (t_vals - t_vals.mean()) / (t_vals.std() + 1e-8)
        p_norm = (p_vals - p_vals.mean()) / (p_vals.std() + 1e-8)
        cos_sim = np.dot(t_norm, p_norm) / (
            np.linalg.norm(t_norm) * np.linalg.norm(p_norm)
        )

        if abs(corr) >= config.high_overlap_threshold:
            overlap_type = "extreme"
        elif abs(corr) >= config.overlap_threshold:
            overlap_type = "high"
        elif abs(corr) >= 0.5:
            overlap_type = "medium"
        else:
            overlap_type = "low"

        overlaps.append(
            OverlapResult(
                factor_a=target_factor,
                factor_b=peer,
                correlation=float(corr),
                rank_overlap=float(rank_overlap),
                cosine_similarity=float(cos_sim),
                is_high_overlap=abs(corr) >= config.overlap_threshold,
                overlap_type=overlap_type,
            )
        )
    return overlaps


def _calculate_factor_scores(
    peer_factors: list[str],
    overlaps: list[OverlapResult],
    config: CrowdingConfig,
) -> list[CrowdingScore]:
    factor_scores = []
    for peer in peer_factors:
        peer_overlaps = [o for o in overlaps if o.factor_b == peer]
        if not peer_overlaps:
            continue

        corrs = [o.correlation for o in peer_overlaps]
        avg_corr = np.mean(np.abs(corrs))
        max_corr = np.max(np.abs(corrs))
        high_count = sum(1 for c in corrs if abs(c) >= config.overlap_threshold)
        crowding_score = min(100, avg_corr * 100 + high_count * 10)

        if crowding_score >= 80:
            level = "extreme"
        elif crowding_score >= 60:
            level = "high"
        elif crowding_score >= 40:
            level = "medium"
        else:
            level = "low"

        top_5 = sorted(peer_overlaps, key=lambda x: abs(x.correlation), reverse=True)[
            :5
        ]
        top_overlaps = [(o.factor_b, float(o.correlation)) for o in top_5]
        factor_scores.append(
            CrowdingScore(
                factor_name=peer,
                avg_correlation=float(avg_corr),
                max_correlation=float(max_corr),
                high_overlap_count=high_count,
                crowding_score=float(crowding_score),
                crowding_level=level,
                top_overlaps=top_overlaps,
            )
        )
    return factor_scores


def analyze_crowding_overlap(
    factor_panel: pd.DataFrame,
    target_factor: str,
    peer_factor_names: list[str] | None = None,
    config: CrowdingConfig | None = None,
) -> CrowdingResult:
    """因子拥挤度分析主函数

    Args:
        factor_panel: (n_dates, n_factors) 因子面板
        target_factor: 目标因子值
        peer_factor_names: 对比因子列表 (默认除目标外所有)
        config: 配置

    Returns:
        CrowdingResult
    """
    config = config or CrowdingConfig()

    # 获取对比因子
    all_factors = factor_panel.columns.tolist()
    if peer_factor_names is None:
        peer_factors = [f for f in all_factors if f != target_factor]
    else:
        peer_factors = [
            f for f in peer_factor_names if f in all_factors and f != target_factor
        ]

    if not peer_factors:
        raise ValueError("No peer factors available for comparison")

    # 获取目标因子序列
    target_series = factor_panel[target_factor].dropna()

    overlaps = _calculate_peer_overlaps(
        factor_panel, target_factor, target_series, peer_factors, config
    )
    factor_scores = _calculate_factor_scores(peer_factors, overlaps, config)

    # 整体拥挤度
    if factor_scores:
        overall_score = np.mean([s.crowding_score for s in factor_scores])
        overall_score = float(overall_score)
    else:
        overall_score = 0.0

    if overall_score >= 80:
        overall_level = "extreme"
    elif overall_score >= 60:
        overall_level = "high"
    elif overall_score >= 40:
        overall_level = "medium"
    else:
        overall_level = "low"

    # 滚动拥挤度动态。
    crowding_trend = None
    crowding_vol = 0.0

    # 风险提示
    warnings = []
    high_overlap_count = sum(1 for o in overlaps if o.is_high_overlap)
    if high_overlap_count > len(overlaps) * 0.3:
        warnings.append(
            f"High overlap ratio: {high_overlap_count}/{len(overlaps)} "
            "factors highly correlated"
        )

    max_corr = max([abs(o.correlation) for o in overlaps]) if overlaps else 0
    if max_corr > 0.95:
        warnings.append(f"Extreme correlation detected: {max_corr:.3f}")

    if len(overlaps) > 20 and high_overlap_count > 5:
        warnings.append(
            "Multiple high-overlap factors may indicate systematic crowding"
        )

    return CrowdingResult(
        target_factor=target_factor,
        peer_factors=peer_factors,
        overall_crowding_score=overall_score,
        crowding_level=overall_level,
        overlaps=overlaps,
        factor_scores=factor_scores,
        crowding_trend=crowding_trend,
        crowding_volatility=crowding_vol,
        risk_warnings=warnings,
    )


def analyze_crowding_dynamics(
    factor_panel: pd.DataFrame,
    window: int = 60,
    step: int = 5,
) -> pd.DataFrame:
    """计算拥挤度动态序列"""
    n_dates = len(factor_panel)
    factor_panel.columns.tolist()

    results = []
    dates = []

    for i in range(window, n_dates, step):
        date = factor_panel.index[i]
        sub_panel = factor_panel.iloc[i - window : i]

        # 计算平均相关性
        corr_matrix = sub_panel.corr(method="spearman")
        np.fill_diagonal(corr_matrix.values, 0)
        avg_corr = corr_matrix.abs().mean().mean()

        # 高相关对数
        upper_tri = np.triu_indices_from(corr_matrix, k=1)
        high_corr_count = np.sum(np.abs(corr_matrix.values[upper_tri]) > 0.7)

        results.append(
            {
                "date": date,
                "avg_correlation": avg_corr,
                "high_corr_pairs": high_corr_count,
                "max_correlation": np.max(np.abs(corr_matrix.values[upper_tri])),
            }
        )
        dates.append(date)

    return pd.DataFrame(results, index=dates)


def compute_factor_similarity_matrix(
    factor_panel: pd.DataFrame,
    method: str = "correlation",
) -> pd.DataFrame:
    """计算因子相似度矩阵"""
    if method == "correlation":
        return factor_panel.corr(method="spearman")
    if method == "cosine":
        # 标准化后计算余弦相似度
        normalized = (factor_panel - factor_panel.mean()) / (factor_panel.std() + 1e-8)
        sim = cosine_similarity(normalized.T)
        return pd.DataFrame(
            sim, index=factor_panel.columns, columns=factor_panel.columns
        )
    if method == "rank_overlap":
        # 排名重叠度
        ranks = factor_panel.rank()
        n = len(factor_panel.columns)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    sim_matrix[i, j] = 1.0
                else:
                    diff = (ranks.iloc[:, i] - ranks.iloc[:, j]).abs().mean()
                    sim_matrix[i, j] = 1 - diff / n
        return pd.DataFrame(
            sim_matrix, index=factor_panel.columns, columns=factor_panel.columns
        )
    raise ValueError(f"Unknown method: {method}")


def cluster_factors_by_crowding(
    factor_panel: pd.DataFrame,
    n_clusters: int = 5,
    method: str = "correlation",
) -> dict[int, list[str]]:
    """基于拥挤度聚类因子"""
    sim_matrix = compute_factor_similarity_matrix(factor_panel, method)
    dist_matrix = 1 - sim_matrix.abs()

    # 层次聚类
    condensed = spatial.distance.squareform(dist_matrix.values)
    linkage_matrix = linkage(condensed, method="ward")
    labels = fcluster(linkage_matrix, n_clusters, criterion="maxclust")

    clusters = {}
    for i, factor in enumerate(sim_matrix.columns):
        cluster_id = labels[i] - 1
        if cluster_id not in clusters:
            clusters[cluster_id] = []
        clusters[cluster_id].append(factor)

    return clusters


def compute_crowding_risk_metrics(
    factor_panel: pd.DataFrame,
    portfolio_weights: pd.DataFrame,
) -> dict[str, float]:
    """计算组合层面的拥挤度风险指标"""
    # 因子加载
    common_dates = factor_panel.index.intersection(portfolio_weights.index)
    common_factors = factor_panel.columns.intersection(portfolio_weights.columns)

    if len(common_dates) < 10 or len(common_factors) < 2:
        return {"crowding_risk": 0.0, "factor_concentration": 0.0}

    factor_sub = factor_panel.loc[common_dates, common_factors]
    weight_sub = portfolio_weights.loc[common_dates, common_factors]

    # 因子拥挤度加权
    corr_matrix = factor_sub.corr(method="spearman")
    np.fill_diagonal(corr_matrix.values, 0)

    # 组合拥挤度 = w' * |corr| * w
    avg_weights = weight_sub.mean()
    crowding_risk = avg_weights.values @ corr_matrix.abs().values @ avg_weights.values

    # 因子集中度
    factor_concentration = np.sum(avg_weights**2)

    return {
        "crowding_risk": float(crowding_risk),
        "factor_concentration": float(factor_concentration),
        "avg_factor_correlation": float(corr_matrix.abs().mean().mean()),
    }


__all__ = [
    "CrowdingConfig",
    "analyze_crowding_overlap",
    "CrowdingResult",
    "OverlapResult",
    "CrowdingScore",
    "analyze_crowding_dynamics",
    "compute_factor_similarity_matrix",
    "cluster_factors_by_crowding",
    "compute_crowding_risk_metrics",
]
