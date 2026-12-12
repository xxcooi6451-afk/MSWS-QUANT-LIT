"""Pairwise factor correlation analysis and redundancy detection."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.data.factor_store import load_factor
from quant.exceptions import ConfigurationError
from quant.services.factor_catalog import list_factor_leaderboard

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CorrelationResult:
    """Correlation matrix and redundancy warnings for a set of factors."""

    factor_names: list[str]
    matrix: list[list[float]]
    high_correlation_pairs: list[dict[str, Any]]
    max_abs_correlation: float


@dataclass(frozen=True)
class ClusteredCorrelationResult:
    """Correlation matrix with hierarchical clustering."""

    factor_names: list[str]
    matrix: list[list[float]]
    clustered_matrix: list[list[float]]
    cluster_order: list[int]
    clusters: list[dict[str, Any]]
    high_correlation_pairs: list[dict[str, Any]]
    max_abs_correlation: float


def compute_correlation_matrix(
    factor_panels: dict[str, pd.DataFrame],
    threshold: float = 0.8,
    method: str = "spearman",
) -> CorrelationResult:
    """Compute pairwise correlations between factors.

    Args:
        factor_panels: Dict of factor_name -> DataFrame (dates x symbols).
        threshold: Pairs above this absolute correlation are flagged.
        method: "spearman" (rank, default) or "pearson".

    Returns:
        CorrelationResult with matrix, warnings, and max correlation.
    """
    names = sorted(factor_panels.keys())
    n = len(names)
    if n < 2:
        return CorrelationResult(
            factor_names=names,
            matrix=[],
            high_correlation_pairs=[],
            max_abs_correlation=0.0,
        )

    matrix = np.zeros((n, n))
    high_pairs: list[dict[str, Any]] = []
    max_abs = 0.0

    for i in range(n):
        for j in range(i, n):
            if i == j:
                matrix[i][j] = 1.0
                continue

            f1 = factor_panels[names[i]].stack()
            f2 = factor_panels[names[j]].stack()

            aligned = pd.concat([f1, f2], axis=1, join="inner")
            aligned.columns = ["f1", "f2"]
            aligned = aligned.dropna()

            if len(aligned) < 10:
                corr = 0.0
            elif method == "spearman":
                corr = aligned["f1"].corr(aligned["f2"], method="spearman")
            else:
                corr = aligned["f1"].corr(aligned["f2"])

            corr = float(corr) if not np.isnan(corr) else 0.0
            matrix[i][j] = corr
            matrix[j][i] = corr

            abs_corr = abs(corr)
            max_abs = max(max_abs, abs_corr)

            if abs_corr >= threshold:
                high_pairs.append({
                    "factor_1": names[i],
                    "factor_2": names[j],
                    "correlation": round(corr, 4),
                })

    return CorrelationResult(
        factor_names=names,
        matrix=[[round(float(v), 4) for v in row] for row in matrix],
        high_correlation_pairs=sorted(
            high_pairs, key=lambda p: abs(p["correlation"]), reverse=True
        ),
        max_abs_correlation=round(max_abs, 4),
    )


#: |相关性| 峰值分档，口径与 CrowdingConfig 的 0.7 / 0.9 阈值对齐。
_CROWDING_LEVELS = ((0.90, "extreme"), (0.70, "high"), (0.50, "medium"))


def _crowding_level(max_abs_correlation: float) -> str:
    for threshold, label in _CROWDING_LEVELS:
        if max_abs_correlation >= threshold:
            return label
    return "low"


def summarize_crowding(result: CorrelationResult | ClusteredCorrelationResult) -> dict[str, Any]:
    """从相关性矩阵派生**拥挤度 / 重叠度**摘要。

    每个因子给出与同侪的 |相关性| 均值与峰值（按峰值降序），外加整体档位与
    高重叠对数量——用来回答「这批因子里谁最冗余、整体是否拥挤」。
    ``CorrelationResult`` 与 ``ClusteredCorrelationResult`` 都适用；
    因子少于两个时返回空列表 + ``low``。
    """
    names = list(result.factor_names)
    matrix = result.matrix or []
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        row = matrix[i] if i < len(matrix) else []
        peers = [
            abs(float(row[j]))
            for j in range(len(names))
            if j != i and j < len(row)
        ]
        if not peers:
            continue
        rows.append({
            "factor": name,
            "avg_abs_correlation": round(sum(peers) / len(peers), 4),
            "max_abs_correlation": round(max(peers), 4),
            "peer_count": len(peers),
        })
    rows.sort(key=lambda item: item["max_abs_correlation"], reverse=True)
    return {
        "level": _crowding_level(float(result.max_abs_correlation or 0.0)),
        "max_abs_correlation": result.max_abs_correlation,
        "high_overlap_pairs": len(result.high_correlation_pairs or ()),
        "factors": rows,
    }


def _hierarchical_clustering(corr_matrix: np.ndarray, n_clusters: int | None = None) -> tuple[list[int], list[dict[str, Any]]]:
    """Perform hierarchical clustering on correlation matrix.

    Returns:
        cluster_order: Reordered indices
        clusters: List of cluster dicts with member indices
    """
    try:
        from scipy.cluster.hierarchy import dendrogram, fcluster, linkage  # type: ignore[import-untyped]
        from scipy.spatial.distance import squareform  # type: ignore[import-untyped]
    except ImportError:
        # Fallback: return original order if scipy not available
        n = corr_matrix.shape[0]
        return list(range(n)), [{"cluster_id": 0, "members": list(range(n)), "size": n}]

    # Convert correlation to distance (1 - |corr|)
    dist_matrix = 1 - np.abs(corr_matrix)
    np.fill_diagonal(dist_matrix, 0)

    # Ensure symmetric
    dist_matrix = (dist_matrix + dist_matrix.T) / 2

    # Condensed distance matrix for linkage
    condensed = squareform(dist_matrix, checks=False)

    # Hierarchical clustering with Ward linkage
    linkage_matrix = linkage(condensed, method="ward")

    # Determine number of clusters
    if n_clusters is None:
        # Use distance threshold to auto-determine clusters
        n_clusters = max(2, min(len(corr_matrix) // 3, 10))

    cluster_labels = fcluster(linkage_matrix, n_clusters, criterion="maxclust")

    # Get dendrogram leaf order for reordering
    dendro = dendrogram(linkage_matrix, no_plot=True)
    cluster_order = dendro["leaves"]

    # Build cluster info
    clusters = []
    for cluster_id in range(1, n_clusters + 1):
        members = [i for i, label in enumerate(cluster_labels) if label == cluster_id]
        if members:
            clusters.append({
                "cluster_id": cluster_id - 1,
                "members": members,
                "size": len(members),
                "factor_names": [f"factor_{i}" for i in members]  # Will be replaced with actual names
            })

    return cluster_order, clusters


def compute_clustered_correlation(
    factor_panels: dict[str, pd.DataFrame],
    threshold: float = 0.8,
    method: str = "spearman",
    n_clusters: int | None = None,
) -> ClusteredCorrelationResult:
    """Compute correlation matrix with hierarchical clustering for heatmap visualization.

    Args:
        factor_panels: Dict of factor_name -> DataFrame (dates x symbols).
        threshold: Pairs above this absolute correlation are flagged.
        method: "spearman" (rank, default) or "pearson".
        n_clusters: Number of clusters (auto if None).

    Returns:
        ClusteredCorrelationResult with reordered matrix and cluster info.
    """
    names = sorted(factor_panels.keys())
    n = len(names)
    if n < 2:
        return ClusteredCorrelationResult(
            factor_names=names,
            matrix=[],
            clustered_matrix=[],
            cluster_order=[],
            clusters=[],
            high_correlation_pairs=[],
            max_abs_correlation=0.0,
        )

    # Compute base correlation matrix
    matrix = np.zeros((n, n))
    high_pairs: list[dict[str, Any]] = []
    max_abs = 0.0

    for i in range(n):
        for j in range(i, n):
            if i == j:
                matrix[i][j] = 1.0
                continue

            f1 = factor_panels[names[i]].stack()
            f2 = factor_panels[names[j]].stack()

            aligned = pd.concat([f1, f2], axis=1, join="inner")
            aligned.columns = ["f1", "f2"]
            aligned = aligned.dropna()

            if len(aligned) < 10:
                corr = 0.0
            elif method == "spearman":
                corr = aligned["f1"].corr(aligned["f2"], method="spearman")
            else:
                corr = aligned["f1"].corr(aligned["f2"])

            corr = float(corr) if not np.isnan(corr) else 0.0
            matrix[i][j] = corr
            matrix[j][i] = corr

            abs_corr = abs(corr)
            max_abs = max(max_abs, abs_corr)

            if abs_corr >= threshold:
                high_pairs.append({
                    "factor_1": names[i],
                    "factor_2": names[j],
                    "correlation": round(corr, 4),
                })

    # Perform hierarchical clustering
    cluster_order, clusters = _hierarchical_clustering(matrix, n_clusters)

    # Reorder matrix according to cluster order
    clustered_matrix = matrix[np.ix_(cluster_order, cluster_order)]

    # Update cluster factor names
    for cluster in clusters:
        cluster["factor_names"] = [names[i] for i in cluster["members"]]

    return ClusteredCorrelationResult(
        factor_names=names,
        matrix=[[round(float(v), 4) for v in row] for row in matrix],
        clustered_matrix=[[round(float(v), 4) for v in row] for row in clustered_matrix],
        cluster_order=cluster_order,
        clusters=clusters,
        high_correlation_pairs=sorted(
            high_pairs, key=lambda p: abs(p["correlation"]), reverse=True
        ),
        max_abs_correlation=round(max_abs, 4),
    )


def compute_stored_factor_correlation(
    *,
    limit: int = 10,
    threshold: float = 0.8,
    method: str = "spearman",
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Correlate the highest-scoring generated factors persisted in factor_store."""
    if not 2 <= limit <= 30:
        raise ConfigurationError("limit must be between 2 and 30")
    if not 0.1 <= threshold <= 1.0:
        raise ConfigurationError("threshold must be between 0.1 and 1.0")
    if method not in ("spearman", "pearson"):
        raise ConfigurationError("method must be spearman or pearson")

    leaderboard = list_factor_leaderboard(
        category="generated", limit=limit, root=root
    )["factors"]
    panels: dict[str, pd.DataFrame] = {}
    for entry in leaderboard:
        name = str(entry["name"])
        try:
            panels[name] = load_factor("generated", name, root=root)
        except Exception:
            logger.warning("skipping unavailable generated factor %s", name)

    result = compute_correlation_matrix(
        panels, threshold=threshold, method=method
    )
    return {
        "ok": True,
        "count": len(panels),
        "factor_names": result.factor_names,
        "matrix": result.matrix,
        "high_correlation_pairs": result.high_correlation_pairs,
        "max_abs_correlation": result.max_abs_correlation,
        "crowding": summarize_crowding(result),
    }


def compute_stored_factor_correlation_clustered(
    *,
    limit: int = 20,
    threshold: float = 0.7,
    method: str = "spearman",
    n_clusters: int | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Correlate stored factors with hierarchical clustering for heatmap."""
    if not 2 <= limit <= 50:
        raise ConfigurationError("limit must be between 2 and 50")
    if not 0.1 <= threshold <= 1.0:
        raise ConfigurationError("threshold must be between 0.1 and 1.0")
    if method not in ("spearman", "pearson"):
        raise ConfigurationError("method must be spearman or pearson")

    leaderboard = list_factor_leaderboard(
        category="generated", limit=limit, root=root
    )["factors"]
    panels: dict[str, pd.DataFrame] = {}
    for entry in leaderboard:
        name = str(entry["name"])
        try:
            panels[name] = load_factor("generated", name, root=root)
        except Exception:
            logger.warning("skipping unavailable generated factor %s", name)

    result = compute_clustered_correlation(
        panels, threshold=threshold, method=method, n_clusters=n_clusters
    )
    return {
        "ok": True,
        "count": len(panels),
        "factor_names": result.factor_names,
        "matrix": result.matrix,
        "clustered_matrix": result.clustered_matrix,
        "cluster_order": result.cluster_order,
        "clusters": result.clusters,
        "high_correlation_pairs": result.high_correlation_pairs,
        "max_abs_correlation": result.max_abs_correlation,
        "crowding": summarize_crowding(result),
    }
