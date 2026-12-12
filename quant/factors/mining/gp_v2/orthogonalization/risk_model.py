"""Barra 风格风险模型中性化模块

实现：
- 风险因子定义 (行业、风格、国家等)
- 因子中性化：回归残差法、投影法
- 协方差矩阵估计 (收缩、因子模型)
- 因子模型协方差分解
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import linalg
from sklearn.covariance import OAS, EmpiricalCovariance, LedoitWolf


class RiskFactorType(Enum):
    """风险因子类型"""
    INDUSTRY = "industry"       # 行业
    STYLE = "style"             # 风格 (规模、价值、动量、波动率)
    COUNTRY = "country"         # 国家/地区
    CURRENCY = "currency"       # 货币
    CUSTOM = "custom"           # 自定义

@dataclass
class RiskFactor:
    """风险因子定义"""
    name: str
    factor_type: RiskFactorType
    description: str = ""
    loadings: np.ndarray | None = None  # (n_assets,) 每只资产的因子暴露
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.factor_type, str):
            self.factor_type = RiskFactorType(self.factor_type)


@dataclass
class RiskModelConfig:
    """风险模型配置"""
    # 协方差估计方法
    covariance_method: str = "ledoit_wolf"  # "sample", "ledoit_wolf", "oas", "factor_model"

    # 收缩参数
    shrinkage_delta: float = 0.5

    # 因子模型参数
    max_factors: int = 50
    min_factor_variance: float = 1e-6

    # 中性化方法
    neutralization_method: str = "regression"  # "regression", "projection", "iterative"

    # 正则化
    ridge_lambda: float = 1e-4

    # 行业分类
    industry_classification: str = "sw"  # "sw", "csrc", "gic"


class BarraRiskModel:
    """Barra 风格多因子风险模型

    核心公式：Σ = B * F * B' + D
    - B: 因子载荷矩阵
    - F: 因子协方差矩阵
    - D: 特质风险对角矩阵
    """

    def __init__(self, config: RiskModelConfig | None = None):
        self.config = config or RiskModelConfig()
        self.factors: list[RiskFactor] = []
        self.factor_names: list[str] = []
        self.B: np.ndarray | None = None  # (n_assets, n_factors)
        self.F: np.ndarray | None = None  # (n_factors, n_factors)
        self.D: np.ndarray | None = None  # (n_assets,) 对角阵
        self.specific_var: np.ndarray | None = None
        self._fitted = False

    def add_factor(self, factor: RiskFactor) -> None:
        """添加风险因子"""
        self.factors.append(factor)
        self.factor_names.append(factor.name)

    def add_factors(self, factors: list[RiskFactor]) -> None:
        for f in factors:
            self.add_factor(f)

    def build_factor_loadings(
        self,
        asset_data: pd.DataFrame,
        factor_exposures: dict[str, npt.NDArray[np.float64]],
    ) -> npt.NDArray[np.float64]:
        """构建因子载荷矩阵 B

        Args:
            asset_data: 资产基本数据
            factor_exposures: {factor_name: exposure_array} 字典

        Returns:
            B: (n_assets, n_factors) 载荷矩阵
        """
        n_assets = len(asset_data)
        n_factors = len(self.factors)
        B: npt.NDArray[np.float64] = np.zeros((n_assets, n_factors), dtype=np.float64)

        for i, factor in enumerate(self.factors):
            if factor.name in factor_exposures:
                exposure = factor_exposures[factor.name]
                if len(exposure) == n_assets:
                    B[:, i] = exposure
                else:
                    # 尝试对齐
                    raise ValueError(f"Exposure length mismatch for {factor.name}")
            elif factor.loadings is not None:
                B[:, i] = factor.loadings

        # 行业因子：独热编码
        industry_factors = [f for f in self.factors if f.factor_type == RiskFactorType.INDUSTRY]
        for ind_factor in industry_factors:
            if ind_factor.name in factor_exposures:
                idx = self.factor_names.index(ind_factor.name)
                B[:, idx] = factor_exposures[ind_factor.name]

        self.B = B
        return B

    def estimate_factor_covariance(
        self,
        factor_returns: pd.DataFrame,
        method: str = "ledoit_wolf",
    ) -> npt.NDArray[np.float64]:
        """估计因子协方差矩阵 F

        Args:
            factor_returns: (n_periods, n_factors) 因子收益率面板
            method: 估计方法

        Returns:
            F: (n_factors, n_factors) 因子协方差
        """
        n_periods, n_factors = factor_returns.shape

        if method == "sample":
            F = np.cov(factor_returns.values, rowvar=False)
        elif method == "ledoit_wolf":
            lw = LedoitWolf()
            lw.fit(factor_returns.values)
            F = lw.covariance_
        elif method == "oas":
            oas = OAS()
            oas.fit(factor_returns.values)
            F = oas.covariance_
        elif method == "factor_model":
            # 使用更简单的因子模型估计
            emp = EmpiricalCovariance()
            emp.fit(factor_returns.values)
            F = emp.covariance_
        else:
            raise ValueError(f"Unknown covariance method: {method}")

        # 确保正定
        F = self._ensure_positive_definite(F)
        self.F = F
        return F

    def _ensure_positive_definite(self, matrix: npt.NDArray[np.float64], min_eigenval: float = 1e-8) -> npt.NDArray[np.float64]:
        """确保矩阵正定"""
        eigenvals, eigenvecs = linalg.eigh(matrix)
        eigenvals = np.maximum(eigenvals, min_eigenval)
        return eigenvecs @ np.diag(eigenvals) @ eigenvecs.T

    def estimate_specific_risk(
        self,
        asset_returns: pd.DataFrame,
        factor_returns: pd.DataFrame,
        B: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """估计特质风险 D

        通过回归：r = B * f + ε，ε 的方差即为特质风险
        """
        n_assets = asset_returns.shape[1]
        n_factors = factor_returns.shape[1]

        # 对齐数据
        common_dates = asset_returns.index.intersection(factor_returns.index)
        asset_ret = asset_returns.loc[common_dates].values
        factor_ret = factor_returns.loc[common_dates].values

        specific_vars = np.zeros(n_assets)

        for i in range(n_assets):
            y = asset_ret[:, i]
            X = B[i, :].reshape(1, -1) * factor_ret  # (n_periods, n_factors)
            # 简化：使用 OLS
            try:
                beta = linalg.lstsq(X, y, cond=None)[0]
                residuals = y - X @ beta
                specific_vars[i] = np.var(residuals)
            except Exception:
                specific_vars[i] = np.var(y)

        self.specific_var = specific_vars
        self.D = np.diag(specific_vars)
        return specific_vars

    def fit(
        self,
        asset_returns: pd.DataFrame,
        factor_exposures: dict[str, npt.NDArray[np.float64]],
        factor_returns: pd.DataFrame,
        asset_data: pd.DataFrame | None = None,
    ) -> "BarraRiskModel":
        """完整拟合风险模型"""
        # 1. 构建载荷矩阵
        if asset_data is None:
            asset_data = pd.DataFrame(index=asset_returns.columns)
        B = self.build_factor_loadings(asset_data, factor_exposures)

        # 2. 估计因子协方差
        self.estimate_factor_covariance(factor_returns)

        # 3. 估计特质风险
        self.estimate_specific_risk(asset_returns, factor_returns, B)

        self._fitted = True
        return self

    def get_covariance_matrix(self) -> npt.NDArray[np.float64]:
        """获取完整协方差矩阵：Σ = BFB' + D"""
        if not self._fitted:
            raise ValueError("Model not fitted")
        assert self.B is not None and self.F is not None and self.D is not None
        return self.B @ self.F @ self.B.T + self.D

    def get_factor_contribution(self) -> dict[str, npt.NDArray[np.float64]]:
        """获取各因子对总风险的贡献"""
        if not self._fitted:
            raise ValueError("Model not fitted")
        assert self.B is not None and self.F is not None and self.D is not None

        total_var = np.diag(self.get_covariance_matrix())
        contributions: dict[str, npt.NDArray[np.float64]] = {}

        for i, fname in enumerate(self.factor_names):
            # 第 i 个因子的边际贡献
            bi = self.B[:, i:i+1]
            fi = self.F[i, i]
            contrib = (bi @ bi.T * fi).diagonal()
            contributions[fname] = contrib / total_var

        # 特质风险贡献
        contributions["specific"] = np.diag(self.D) / total_var

        return contributions


def neutralize_factor(
    factor: npt.NDArray[np.float64],
    risk_factors: npt.NDArray[np.float64],
    method: str = "regression",
    weights: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """单因子中性化

    Args:
        factor: (n_assets,) 目标因子值
        risk_factors: (n_assets, n_risk) 风险因子暴露矩阵
        method: "regression" (回归残差), "projection" (正交投影)
        weights: (n_assets,) 加权最小二乘权重

    Returns:
        neutralized: (n_assets,) 中性化后因子值
    """
    n_assets = len(factor)
    n_risk = risk_factors.shape[1]

    # 添加截距项
    X = np.column_stack([np.ones(n_assets), risk_factors])

    if method == "regression":
        # 加权最小二乘法
        if weights is not None:
            W = np.diag(weights)
            XtWX = X.T @ W @ X
            XtWy = X.T @ W @ factor
        else:
            XtWX = X.T @ X
            XtWy = X.T @ factor

        # 加正则化防止奇异
        ridge = 1e-6
        beta = linalg.solve(XtWX + ridge * np.eye(n_risk + 1), XtWy, assume_a="pos")
        return factor - X @ beta

    if method == "projection":
        # 正交投影：P = I - X(X"X)^-1 X"
        P = np.eye(n_assets) - X @ linalg.inv(X.T @ X) @ X.T
        return P @ factor

    raise ValueError(f"Unknown neutralization method: {method}")


def neutralize_factors(
    factors: npt.NDArray[np.float64],
    risk_factors: npt.NDArray[np.float64],
    method: str = "regression",
    weights: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """批量因子中性化

    Args:
        factors: (n_assets, n_factors) 因子矩阵
        risk_factors: (n_assets, n_risk) 风险因子暴露

    Returns:
        neutralized: (n_assets, n_factors) 中性化后因子矩阵
    """
    n_factors = factors.shape[1]
    result = np.zeros_like(factors)

    for i in range(n_factors):
        result[:, i] = neutralize_factor(factors[:, i], risk_factors, method, weights)

    return result


def estimate_factor_covariance(
    factor_returns: pd.DataFrame,
    method: str = "ledoit_wolf",
    shrinkage: float = 0.5,
) -> npt.NDArray[np.float64]:
    """估计因子协方差矩阵 (独立函数版本)"""
    if method == "sample":
        return np.cov(factor_returns.values, rowvar=False)
    if method == "ledoit_wolf":
        lw = LedoitWolf()
        lw.fit(factor_returns.values)
        return lw.covariance_
    if method == "oas":
        oas = OAS()
        oas.fit(factor_returns.values)
        return oas.covariance_
    if method == "shrinkage":
        # 手动收缩：向单位矩阵收缩
        sample_cov = np.cov(factor_returns.values, rowvar=False)
        n = sample_cov.shape[0]
        trace = np.trace(sample_cov)
        target = np.eye(n) * trace / n
        return shrinkage * target + (1 - shrinkage) * sample_cov
    raise ValueError(f"Unknown method: {method}")


def factor_model_covariance(
    B: npt.NDArray[np.float64],
    F: npt.NDArray[np.float64],
    D: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """因子模型协方差：Σ = BFB" + D"""
    return B @ F @ B.T + D


def pca_risk_model(
    returns: pd.DataFrame,
    n_factors: int = 10,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """PCA 风险模型：从收益率提取统计因子

    Returns:
        B: 载荷矩阵
        F: 因子协方差
        D: 特质风险
    """
    from sklearn.decomposition import PCA

    X = returns.values
    pca = PCA(n_components=n_factors)
    factor_returns = pca.fit_transform(X)
    B = pca.components_.T  # (n_assets, n_factors)
    F = np.cov(factor_returns, rowvar=False)

    # 特质风险
    reconstructed = factor_returns @ pca.components_
    residuals = X - reconstructed
    D = np.diag(np.var(residuals, axis=0))

    return B, F, D


__all__ = [
    "RiskFactorType",
    "RiskFactor",
    "RiskModelConfig",
    "BarraRiskModel",
    "neutralize_factor",
    "neutralize_factors",
    "estimate_factor_covariance",
    "factor_model_covariance",
    "pca_risk_model",
]
