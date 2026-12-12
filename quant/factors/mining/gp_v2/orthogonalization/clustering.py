"""因子聚类与代表性因子选择模块

实现：
- 层次聚类
- 相关性聚类
- 代表性因子选择
- 因子去重
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import DBSCAN, KMeans


class ClusteringMethod(Enum):
    """聚类方法"""

    HIERARCHICAL = "hierarchical"
    KMEANS = "kmeans"
    DBSCAN = "dbscan"
    AFFINITY_PROPAGATION = "affinity_propagation"
    SPECTRAL = "spectral"


@dataclass
class ClusteringConfig:
    """聚类配置"""

    method: ClusteringMethod = ClusteringMethod.HIERARCHICAL
    n_clusters: int | None = None
    threshold: float = 0.7  # 相关性阈值
    linkage: str = "ward"  # "ward", "complete", "average", "single"
    metric: str = "correlation"  # 距离度量
    min_cluster_size: int = 2
    max_clusters: int = 50

    # KMeans 参数
    kmeans_n_init: int = 10
    kmeans_max_iter: int = 300

    # DBSCAN 参数
    eps: float = 0.5
    min_samples: int = 5


@dataclass
class ClusterResult:
    """聚类结果"""

    labels: np.ndarray  # 每个因子的簇标签
    n_clusters: int
    cluster_centers: np.ndarray | None = None
    silhouette_score: float = 0.0
    cluster_sizes: dict[int, int] = field(default_factory=dict)
    cluster_members: dict[int, list[int]] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)


class FactorClusterer:
    """因子聚类器

    基于因子相关性矩阵进行聚类，支持多种聚类算法。
    """

    def __init__(self, config: ClusteringConfig | None = None):
        self.config = config or ClusteringConfig()
        self._fitted = False
        self._correlation_matrix: np.ndarray | None = None
        self._feature_names: list[str] = []

    def fit(
        self,
        factor_matrix: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> FactorClusterer:
        """拟合聚类模型"""
        n_samples, n_features = factor_matrix.shape

        # 计算相关性矩阵
        corr_matrix = np.corrcoef(factor_matrix, rowvar=False)
        np.fill_diagonal(corr_matrix, 1.0)

        # 处理 NaN
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

        self._correlation_matrix = corr_matrix
        self._feature_names = feature_names or [
            f"factor_{i}" for i in range(n_features)
        ]

        # 转换为距离矩阵
        dist_matrix = self._correlation_to_distance(corr_matrix)

        # 执行聚类
        labels = self._cluster(dist_matrix)

        self._labels = labels
        self._fitted = True

        return self

    def _correlation_to_distance(self, corr: np.ndarray) -> np.ndarray:
        """相关性转距离"""
        # 使用角度距离：d = sqrt(2 * (1 - corr))
        # 或简单距离：d = 1 - corr
        dist = np.sqrt(2 * (1 - np.abs(corr)))
        # Symmetrize to eliminate floating point asymmetry that would
        # otherwise make scipy.squareform reject the matrix.
        dist = (dist + dist.T) / 2.0
        np.fill_diagonal(dist, 0.0)
        return dist

    def _cluster(self, dist_matrix: np.ndarray) -> np.ndarray:
        """执行聚类"""
        if self.config.method == ClusteringMethod.HIERARCHICAL:
            return self._hierarchical_cluster(dist_matrix)
        if self.config.method == ClusteringMethod.KMEANS:
            return self._kmeans_cluster(dist_matrix)
        if self.config.method == ClusteringMethod.DBSCAN:
            return self._dbscan_cluster(dist_matrix)
        if self.config.method == ClusteringMethod.SPECTRAL:
            return self._spectral_cluster(dist_matrix)
        raise ValueError(f"Unsupported clustering method: {self.config.method}")

    def _hierarchical_cluster(self, dist_matrix: np.ndarray) -> np.ndarray:
        """层次聚类"""

        # 将距离矩阵转换为凝聚层次聚类输入格式
        condensed = squareform(dist_matrix)

        # 链接
        linkage_matrix = linkage(condensed, method=self.config.linkage)

        # 确定簇数
        if self.config.n_clusters is not None:
            labels = fcluster(
                linkage_matrix, self.config.n_clusters, criterion="maxclust"
            )
        else:
            # 基于阈值
            labels = fcluster(
                linkage_matrix, self.config.threshold, criterion="distance"
            )

        return labels - 1  # 转为 0-based

    def _kmeans_cluster(self, dist_matrix: np.ndarray) -> np.ndarray:
        """K-Means 聚类 (使用 MDS 降维后聚类)"""
        from sklearn.manifold import MDS

        # MDS 降维到 2D/3D
        n_components = min(3, dist_matrix.shape[0] - 1)
        mds = MDS(
            n_components=n_components, dissimilarity="precomputed", random_state=42
        )
        embedding = mds.fit_transform(dist_matrix)

        # KMeans
        n_clusters = self.config.n_clusters or min(10, dist_matrix.shape[0] // 2)
        kmeans = KMeans(
            n_clusters=n_clusters,
            n_init=self.config.kmeans_n_init,
            max_iter=self.config.kmeans_max_iter,
            random_state=42,
        )
        return kmeans.fit_predict(embedding)

    def _dbscan_cluster(self, dist_matrix: np.ndarray) -> np.ndarray:
        """DBSCAN 聚类"""

        dbscan = DBSCAN(
            eps=self.config.eps,
            min_samples=self.config.min_samples,
            metric="precomputed",
        )
        labels = dbscan.fit_predict(dist_matrix)

        # 将噪声点 (-1) 分配到最近簇
        if -1 in labels:
            noise_mask = labels == -1
            if not np.all(noise_mask):
                # 为噪声点找最近簇
                for i in np.where(noise_mask)[0]:
                    dists = dist_matrix[i]
                    # 只考虑非噪声点
                    valid = labels != -1
                    if np.any(valid):
                        nearest = np.argmin(dists[valid])
                        labels[i] = labels[valid][nearest]

        return labels

    def _spectral_cluster(self, dist_matrix: np.ndarray) -> np.ndarray:
        """谱聚类"""
        from sklearn.cluster import SpectralClustering

        n_clusters = self.config.n_clusters or min(10, dist_matrix.shape[0] // 2)
        spectral = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            random_state=42,
        )
        # 转换为相似度矩阵
        similarity = 1 - dist_matrix / np.max(dist_matrix)
        return spectral.fit_predict(similarity)

    def get_result(self) -> ClusterResult:
        """获取聚类结果"""
        if not self._fitted:
            raise ValueError("Clusterer not fitted")

        labels = self._labels
        n_clusters = len(np.unique(labels))

        # 计算各簇信息
        cluster_sizes = {}
        cluster_members = {}
        for cluster_id in np.unique(labels):
            members = np.where(labels == cluster_id)[0].tolist()
            cluster_sizes[cluster_id] = len(members)
            cluster_members[cluster_id] = members

        # 计算轮廓系数
        # silhouette is undefined when every sample is its own cluster
        # (n_labels == n_samples) or when there is only a single cluster.
        n_labels = len(np.unique(labels))
        if 1 < n_labels < len(labels):
            from sklearn.metrics import silhouette_score

            dist = self._correlation_to_distance(self._correlation_matrix)
            sil_score = silhouette_score(dist, labels, metric="precomputed")
        else:
            sil_score = 0.0

        return ClusterResult(
            labels=labels,
            n_clusters=n_clusters,
            silhouette_score=sil_score,
            cluster_sizes=cluster_sizes,
            cluster_members=cluster_members,
        )

    def get_cluster_correlation(self, cluster_id: int) -> float:
        """获取簇内平均相关性"""
        if not self._fitted:
            raise ValueError("Clusterer not fitted")

        members = np.where(self._labels == cluster_id)[0]
        if len(members) < 2:
            return 1.0

        sub_corr = self._correlation_matrix[np.ix_(members, members)]
        # 去对角线
        mask = ~np.eye(len(members), dtype=bool)
        return np.mean(sub_corr[mask])

    def get_cluster_representative(
        self, cluster_id: int, criterion: str = "centrality"
    ) -> int:
        """获取簇的代表性因子索引"""
        if not self._fitted:
            raise ValueError("Clusterer not fitted")

        members = np.where(self._labels == cluster_id)[0]
        if len(members) == 1:
            return members[0]

        sub_corr = self._correlation_matrix[np.ix_(members, members)]

        if criterion == "centrality":
            # 中心性：与簇内其他因子平均相关性最高
            avg_corr = np.mean(sub_corr, axis=1)
            return members[np.argmax(avg_corr)]
        if criterion == "max_corr":
            # 最大相关性
            np.fill_diagonal(sub_corr, -1)
            max_corr = np.max(sub_corr, axis=1)
            return members[np.argmax(max_corr)]
        if criterion == "first":
            return members[0]
        return members[0]


def hierarchical_clustering(
    correlation_matrix: np.ndarray,
    n_clusters: int | None = None,
    threshold: float = 0.7,
    linkage: str = "ward",
) -> np.ndarray:
    """层次聚类便捷函数"""
    from scipy.cluster.hierarchy import linkage as _linkage

    dist = np.sqrt(2 * (1 - np.abs(correlation_matrix)))
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist)
    linkage_matrix = _linkage(condensed, method=linkage)

    if n_clusters is not None:
        labels = fcluster(linkage_matrix, n_clusters, criterion="maxclust")
    else:
        labels = fcluster(linkage_matrix, threshold, criterion="distance")

    return labels - 1


def correlation_clustering(
    correlation_matrix: np.ndarray,
    threshold: float = 0.7,
) -> np.ndarray:
    """相关性聚类：基于相关性阈值的简化聚类

    使用贪心算法：按相关性从高到低合并簇
    """
    n = correlation_matrix.shape[0]
    labels = np.arange(n)

    # 获取所有非对角线相关性对
    pairs = []
    for i in range(n):
        pairs.extend(
            (correlation_matrix[i, j], i, j) for j in range(i + 1, n)
        )

    # 按相关性降序排序
    pairs.sort(reverse=True)

    # 并查集
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # 合并高相关性对
    for corr, i, j in pairs:
        if corr >= threshold:
            union(i, j)

    # 压缩路径并分配标签
    for i in range(n):
        labels[i] = find(i)

    # 重新编号标签
    unique_labels = sorted(set(labels))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    return np.array([label_map[label] for label in labels])


def select_representative_factors(
    factor_matrix: np.ndarray,
    correlation_matrix: np.ndarray | None = None,
    n_representatives: int | None = None,
    threshold: float = 0.7,
    method: str = "clustering",
) -> tuple[np.ndarray, list[int]]:
    """选择代表性因子

    Args:
        factor_matrix: (n_samples, n_features) 因子矩阵
        correlation_matrix: 预计算的相关性矩阵
        n_representatives: 目标代表因子数
        threshold: 相关性阈值
        method: "clustering", "greedy", "pca"

    Returns:
        representative_matrix: (n_samples, n_representatives) 代表因子矩阵
        representative_indices: 选中的因子索引列表
    """
    n_samples, n_features = factor_matrix.shape

    if correlation_matrix is None:
        correlation_matrix = np.corrcoef(factor_matrix, rowvar=False)
        np.fill_diagonal(correlation_matrix, 1.0)

    if method in {"clustering", "pca"} and n_representatives is None:
        n_representatives = max(1, n_features // 5)

    if method == "clustering":
        # 使用层次聚类
        labels = hierarchical_clustering(
            correlation_matrix,
            n_clusters=n_representatives,
            threshold=threshold,
        )

        # 每个簇选一个代表
        representatives = []
        for cluster_id in np.unique(labels):
            members = np.where(labels == cluster_id)[0]
            # 选择簇内最中心的因子
            sub_corr = correlation_matrix[np.ix_(members, members)]
            avg_corr = np.mean(sub_corr, axis=1)
            rep_idx = members[np.argmax(avg_corr)]
            representatives.append(rep_idx)

        rep_indices = np.array(representatives)

    elif method == "greedy":
        # 贪心选择：每次选与已选因子相关性最低的
        selected = [0]  # 先选第一个
        remaining = list(range(1, n_features))

        while remaining and (
            n_representatives is None or len(selected) < n_representatives
        ):
            best_idx = None
            best_min_corr = -1

            for idx in remaining:
                # 计算与已选因子的最大相关性
                max_corr = max(abs(correlation_matrix[idx, s]) for s in selected)
                if max_corr < best_min_corr or best_min_corr == -1:
                    best_min_corr = max_corr
                    best_idx = idx

            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)
            else:
                break

        rep_indices = np.array(selected)

    elif method == "pca":
        # PCA 选择：选择在前几个主成分上载荷最大的因子
        from sklearn.decomposition import PCA

        pca = PCA(n_components=min(n_representatives * 2, n_features))
        pca.fit(factor_matrix.T)  # 转置：因子作为样本

        # 选择在前 n 个主成分上载荷绝对值最大的因子
        loadings = np.abs(pca.components_.T)  # (n_features, n_components)
        scores = np.max(loadings, axis=1)
        rep_indices = np.argsort(scores)[::-1][:n_representatives]

    else:
        raise ValueError(f"Unknown method: {method}")

    representative_matrix = factor_matrix[:, rep_indices]
    return representative_matrix, rep_indices.tolist()


def remove_redundant_factors(
    factor_matrix: np.ndarray,
    correlation_matrix: np.ndarray | None = None,
    threshold: float = 0.9,
    keep_best: bool = True,
    scoring: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int]]:
    """移除冗余因子 (高相关性去重)

    Args:
        factor_matrix: (n_samples, n_features) 因子矩阵
        correlation_matrix: 预计算相关性矩阵
        threshold: 相关性阈值，超过此值视为冗余
        keep_best: 是否保留得分最高的因子
        scoring: 每个因子的评分，用于决定保留哪个

    Returns:
        filtered_matrix: 去重后因子矩阵
        kept_indices: 保留的因子索引
    """
    n_samples, n_features = factor_matrix.shape

    if correlation_matrix is None:
        correlation_matrix = np.corrcoef(factor_matrix, rowvar=False)
        np.fill_diagonal(correlation_matrix, 1.0)

    if scoring is None:
        scoring = np.ones(n_features)

    # 找出高相关性对
    redundant_pairs = []
    for i in range(n_features):
        redundant_pairs.extend(
            (i, j, abs(correlation_matrix[i, j]))
            for j in range(i + 1, n_features)
            if abs(correlation_matrix[i, j]) >= threshold
        )

    # 按相关性降序排序
    redundant_pairs.sort(key=lambda x: -x[2])

    # 并查集标记要移除的
    to_remove = set()
    for i, j, _corr in redundant_pairs:
        if i not in to_remove and j not in to_remove:
            if keep_best:
                # 保留得分高的
                if scoring[i] >= scoring[j]:
                    to_remove.add(j)
                else:
                    to_remove.add(i)
            else:
                # 保留第一个遇到的
                to_remove.add(j)

    kept = [i for i in range(n_features) if i not in to_remove]
    filtered = factor_matrix[:, kept]

    return filtered, kept


__all__ = [
    "ClusteringMethod",
    "ClusteringConfig",
    "ClusterResult",
    "FactorClusterer",
    "hierarchical_clustering",
    "correlation_clustering",
    "select_representative_factors",
    "remove_redundant_factors",
]
