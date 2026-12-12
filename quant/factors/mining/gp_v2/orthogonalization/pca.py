"""PCA / IC-PCA 正交化模块
实现：
- 标准 PCA 正交化
- IC 加权 PCA (IC-PCA)：用 ICIR 作为权重进行 PCA，保留高 IC 因子的信息量
- 增量 PCA：支持流式/在线更新
- 因子去相关、降维、重构"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.preprocessing import StandardScaler


@dataclass
class PCAResult:
    """PCA 结果"""
    components: np.ndarray          # (n_components, n_features) - 主成分载荷
    explained_variance: np.ndarray  # 每个主成分解释的方差
    explained_variance_ratio: np.ndarray  # 解释方差比
    singular_values: np.ndarray     # 奇异值
    mean: np.ndarray                # 数据均值
    n_components: int
    feature_names: list[str]

    # IC-PCA 特有
    ic_weights: np.ndarray | None = None
    ic_weighted: bool = False

    def transform(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """投影到主成分空间"""
        X_centered = X - self.mean
        return X_centered @ self.components.T

    def inverse_transform(self, X_pca: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """从主成分空间重构"""
        return X_pca @ self.components + self.mean

    def get_factor_contributions(self) -> pd.DataFrame:
        """获取原始因子对各主成分的贡献度"""
        return pd.DataFrame(
            self.components.T,
            index=self.feature_names,
            columns=[f"PC{i+1}" for i in range(self.n_components)]
        )


@dataclass
class FactorPCA:
    """因子 PCA 正交化器

    支持标准 PCA 与 IC 加权 PCA。
    使用 sklearn 的 PCA 实现，增加了 IC 权重功能。
    """
    n_components: int | None = None
    whiten: bool = False
    svd_solver: str = "auto"  # "auto", "full", "arpack", "randomized"
    random_state: int | None = None

    # 内部状态
    _pca: SklearnPCA | None = field(default=None, init=False, repr=False)
    _scaler: StandardScaler | None = field(default=None, init=False, repr=False)
    _fitted: bool = field(default=False, init=False, repr=False)
    _feature_names: list[str] = field(default_factory=list, init=False, repr=False)
    _ic_weights: npt.NDArray[np.float64] | None = field(default=None, init=False, repr=False)

    @property
    def n_components_(self) -> int:
        """已拟合时的组件数（保证非 None）"""
        assert self.n_components is not None
        return self.n_components

    def fit(
        self,
        factor_matrix: np.ndarray,
        feature_names: list[str] | None = None,
        ic_weights: np.ndarray | None = None,
        standardize: bool = True,
    ) -> FactorPCA:
        """拟合 PCA

        Args:
            factor_matrix: (n_samples, n_features) 因子矩阵
            feature_names: 因子名称列表
            ic_weights: IC 权重 (n_features,)，用于 IC-PCA
            standardize: 是否标准化 (均值 0，方差 1)
        """
        n_samples, n_features = factor_matrix.shape

        if feature_names is None:
            feature_names = [f"factor_{i}" for i in range(n_features)]
        self._feature_names = feature_names
        self._ic_weights = ic_weights

        # n_components is guaranteed to be set after this point
        assert self.n_components is not None

        # 数据预处理
        X: np.ndarray = factor_matrix.astype(np.float64)

        if standardize:
            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(X)
        else:
            self._scaler = None
            X = X - X.mean(axis=0)

        # IC 加权：对特征进行加权
        if ic_weights is not None:
            # 归一化权重
            w = ic_weights / np.sum(np.abs(ic_weights)) if np.sum(np.abs(ic_weights)) > 0 else np.ones(n_features)
            X = X * w  # 对每个特征乘以权重

        # 确定 n_components
        if self.n_components is None:
            self.n_components = min(n_samples, n_features)
        else:
            self.n_components = min(self.n_components, n_samples, n_features)

        # 拟合 PCA
        self._pca = SklearnPCA(
            n_components=self.n_components,
            whiten=self.whiten,
            svd_solver=self.svd_solver,
            random_state=self.random_state,
        )
        self._pca.fit(X)
        self._fitted = True

        return self

    def fit_transform(
        self,
        factor_matrix: npt.NDArray[np.float64],
        feature_names: list[str] | None = None,
        ic_weights: npt.NDArray[np.float64] | None = None,
        standardize: bool = True,
    ) -> npt.NDArray[np.float64]:
        """拟合并转换"""
        self.fit(factor_matrix, feature_names, ic_weights, standardize)
        return self.transform(factor_matrix)

    def transform(self, factor_matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """转换到主成分空间"""
        if not self._fitted:
            raise ValueError("PCA not fitted yet")
        assert self._pca is not None

        X = factor_matrix.astype(np.float64)
        if self._scaler is not None:
            X = self._scaler.transform(X)
        else:
            X = X - self._pca.mean_

        if self._ic_weights is not None:
            w = self._ic_weights / np.sum(np.abs(self._ic_weights)) if np.sum(np.abs(self._ic_weights)) > 0 else np.ones(len(self._ic_weights))
            X = X * w

        return self._pca.transform(X)

    def inverse_transform(self, X_pca: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """逆变换：从主成分空间重构原始因子"""
        if not self._fitted:
            raise ValueError("PCA not fitted yet")
        assert self._pca is not None
        X_reconstructed = self._pca.inverse_transform(X_pca)
        if self._scaler is not None:
            X_reconstructed = self._scaler.inverse_transform(X_reconstructed)
        return X_reconstructed

    def get_result(self) -> PCAResult:
        """获取 PCA 结果对象"""
        if not self._fitted:
            raise ValueError("PCA not fitted yet")
        assert self._pca is not None

        return PCAResult(
            components=self._pca.components_,
            explained_variance=self._pca.explained_variance_,
            explained_variance_ratio=self._pca.explained_variance_ratio_,
            singular_values=self._pca.singular_values_,
            mean=self._pca.mean_,
            n_components=self.n_components_,
            feature_names=self._feature_names,
            ic_weights=self._ic_weights,
            ic_weighted=self._ic_weights is not None,
        )

    def get_orthogonal_factors(self, factor_matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """获取正交化后的因子 (主成分得分)"""
        return self.transform(factor_matrix)

    def get_factor_loadings(self) -> pd.DataFrame:
        """获取因子载荷矩阵"""
        if not self._fitted:
            raise ValueError("PCA not fitted yet")
        assert self._pca is not None
        assert self.n_components is not None
        return pd.DataFrame(
            self._pca.components_.T,
            index=self._feature_names,
            columns=[f"PC{i+1}" for i in range(self.n_components)]
        )

    def get_explained_variance_ratio(self) -> npt.NDArray[np.float64]:
        """获取解释方差比"""
        if not self._fitted:
            raise ValueError("PCA not fitted yet")
        assert self._pca is not None
        return self._pca.explained_variance_ratio_

    def select_components_by_variance(self, threshold: float = 0.95) -> int:
        """根据累计解释方差比选择组件数"""
        if not self._fitted:
            raise ValueError("PCA not fitted yet")
        assert self._pca is not None
        cumsum: npt.NDArray[np.float64] = np.cumsum(self._pca.explained_variance_ratio_)
        return int(np.searchsorted(cumsum, threshold) + 1)


class ICWeightedPCA(FactorPCA):
    """IC 加权 PCA (IC-PCA)

    核心思想：在 PCA 前对因子做 ICIR 加权，使高 IC 因子在主成分中占更大权重。
    这保留了高信息量因子的特征，同时实现正交化。
    """

    def __init__(self, *args: Any, icir_threshold: float = 0.0, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.icir_threshold = icir_threshold

    def fit(
        self,
        factor_matrix: npt.NDArray[np.float64],
        feature_names: list[str] | None = None,
        icir_values: npt.NDArray[np.float64] | None = None,
        standardize: bool = True,
    ) -> "ICWeightedPCA":
        """使用 ICIR 值作为权重拟合"""
        if icir_values is None:
            raise ValueError("IC-PCA requires icir_values")

        # 过滤低 ICIR 因子
        mask = np.abs(icir_values) >= self.icir_threshold
        if not np.any(mask):
            mask = np.abs(icir_values) >= np.percentile(np.abs(icir_values), 25)
        self.mask_ = mask

        filtered_matrix = factor_matrix[:, mask]
        filtered_names = [n for i, n in enumerate(feature_names) if mask[i]] if feature_names else None
        filtered_icir = icir_values[mask]

        # 使用绝对 ICIR 作为权重
        ic_weights = np.abs(filtered_icir)
        ic_weights = ic_weights / np.sum(ic_weights) if np.sum(ic_weights) > 0 else np.ones(len(ic_weights))

        super().fit(filtered_matrix, filtered_names, ic_weights, standardize)
        return self

    def fit_transform(
        self,
        factor_matrix: npt.NDArray[np.float64],
        feature_names: list[str] | None = None,
        icir_values: npt.NDArray[np.float64] | None = None,
        standardize: bool = True,
    ) -> npt.NDArray[np.float64]:
        """拟合并转换。

        基类 ``fit_transform`` 只认 ``ic_weights``，且会在**未过滤**的矩阵上调用
        ``transform``——而本类是按 ICIR 掩码过滤列后再拟合的，两者列数不一致会直接
        报形状错误。这里改为用同一掩码过滤后再转换。
        """
        self.fit(factor_matrix, feature_names, icir_values, standardize)
        return super().transform(factor_matrix[:, self.mask_])

    def transform(self, factor_matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """转换到主成分空间；传入原始宽度矩阵时自动套用拟合时的列掩码。"""
        mask = getattr(self, "mask_", None)
        if mask is not None and factor_matrix.shape[1] == mask.shape[0]:
            factor_matrix = factor_matrix[:, mask]
        return super().transform(factor_matrix)

    @classmethod
    def from_factor_data(
        cls,
        factor_panel: pd.DataFrame,
        icir_series: pd.Series,
        icir_threshold: float = 0.0,
        **kwargs: Any,
    ) -> ICWeightedPCA:
        """从因子面板和 ICIR 序列创建"""
        pca = cls(icir_threshold=icir_threshold, **kwargs)
        factor_matrix = factor_panel.values
        feature_names = factor_panel.columns.tolist()
        icir_values = icir_series.reindex(feature_names).fillna(0).values
        pca.fit(factor_matrix, feature_names, icir_values)
        return pca


def pca_orthogonalize(
    factor_matrix: np.ndarray,
    n_components: int | None = None,
    standardize: bool = True,
) -> tuple[np.ndarray, PCAResult]:
    """标准 PCA 正交化便捷函数

    Args:
        factor_matrix: (n_samples, n_features) 因子矩阵
        n_components: 保留的主成分数
        standardize: 是否标准化

    Returns:
        orthogonal_factors: (n_samples, n_components) 正交化因子
        result: PCAResult 对象
    """
    pca = FactorPCA(n_components=n_components)
    orthogonal = pca.fit_transform(factor_matrix, standardize=standardize)
    return orthogonal, pca.get_result()


def ic_pca_orthogonalize(
    factor_matrix: np.ndarray,
    icir_values: np.ndarray,
    icir_threshold: float = 0.0,
    n_components: int | None = None,
    standardize: bool = True,
) -> tuple[np.ndarray, PCAResult]:
    """IC 加权 PCA 正交化便捷函数

    Args:
        factor_matrix: (n_samples, n_features) 因子矩阵
        icir_values: (n_features,) ICIR 值
        icir_threshold: ICIR 过滤阈值
        n_components: 保留的主成分数
        standardize: 是否标准化

    Returns:
        orthogonal_factors: (n_samples, n_components) 正交化因子
        result: PCAResult 对象
    """
    pca = ICWeightedPCA(n_components=n_components, icir_threshold=icir_threshold)
    orthogonal = pca.fit_transform(factor_matrix, icir_values=icir_values, standardize=standardize)
    return orthogonal, pca.get_result()


def reconstruct_factors(
    pca_result: PCAResult,
    n_components: int | None = None,
) -> npt.NDArray[np.float64]:
    """使用前 n 个主成分重构因子矩阵"""
    if n_components is None:
        n_components = pca_result.n_components
    pca_result.components[:n_components]
    return pca_result.inverse_transform(pca_result.transform(pca_result.mean.reshape(1, -1)))


# =========================================================================
# Incremental PCA (Online Learning)
# =========================================================================

class IncrementalFactorPCA:
    """增量 PCA：支持流式数据的在线更新"""

    def __init__(
        self,
        n_components: int,
        batch_size: int = 100,
        whiten: bool = False,
    ):
        from sklearn.decomposition import IncrementalPCA
        self.n_components = n_components
        self.batch_size = batch_size
        self._ipca = IncrementalPCA(n_components=n_components, whiten=whiten, batch_size=batch_size)
        self._fitted = False
        self._feature_names: list[str] = []

    def partial_fit(self, factor_matrix: npt.NDArray[np.float64], feature_names: list[str] | None = None) -> None:
        """增量拟合"""
        self._ipca.partial_fit(factor_matrix)
        self._fitted = True
        if feature_names:
            self._feature_names = feature_names

    def transform(self, factor_matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if not self._fitted:
            raise ValueError("PCA not fitted yet")
        return self._ipca.transform(factor_matrix)

    def get_explained_variance_ratio(self) -> npt.NDArray[np.float64]:
        return self._ipca.explained_variance_ratio_


__all__ = [
    "PCAResult",
    "FactorPCA",
    "ICWeightedPCA",
    "pca_orthogonalize",
    "ic_pca_orthogonalize",
    "reconstruct_factors",
    "IncrementalFactorPCA",
]
