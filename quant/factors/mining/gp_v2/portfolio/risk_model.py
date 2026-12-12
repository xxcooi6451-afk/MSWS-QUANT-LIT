"""
风险模型模块

提供协方差估计、收缩估计、因子风险模型
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy import linalg
from sklearn.covariance import OAS, LedoitWolf


class CovarianceEstimator(Enum):
    """协方差估计方法"""
    SAMPLE = "sample"
    LEDOIT_WOLF = "ledoit_wolf"
    OAS = "oas"
    FACTOR_MODEL = "factor_model"
    SHRINKAGE = "shrinkage"


@dataclass
class RiskModelConfig:
    """风险模型配置"""
    estimator: CovarianceEstimator = CovarianceEstimator.LEDOIT_WOLF
    shrinkage_delta: float = 0.5
    n_factors: int = 5
    use_prior: bool = True
    min_periods: int = 60
    frequency: str = "D"
    half_life: int = 60


@dataclass
class FactorRiskModel:
    """因子风险模型结果"""
    factor_loadings: np.ndarray
    factor_cov: np.ndarray
    specific_var: np.ndarray
    total_cov: np.ndarray
    r_squared: np.ndarray
    factor_names: list[str]
    asset_names: list[str]


def estimate_covariance(
    returns: np.ndarray,
    method: CovarianceEstimator = CovarianceEstimator.LEDOIT_WOLF,
    shrinkage_delta: float = 0.5,
    half_life: int | None = None,
) -> np.ndarray:
    T, N = returns.shape

    if T < N:
        print("Warning: T=" + str(T) + " < N=" + str(N) + ", using shrinkage estimation")
        method = CovarianceEstimator.LEDOIT_WOLF

    if half_life is not None:
        weights = np.exp(-np.arange(T) / (half_life / np.log(2)))
        weights = weights[::-1]
        weights = weights / weights.sum()
        mean_ret = np.average(returns, axis=0, weights=weights)
        centered = returns - mean_ret
        sample_cov = (centered.T * weights) @ centered
    else:
        sample_cov = np.cov(returns, rowvar=False)

    if method == CovarianceEstimator.SAMPLE:
        return sample_cov

    if method == CovarianceEstimator.LEDOIT_WOLF:
        lw = LedoitWolf(assume_centered=False)
        lw.fit(returns)
        return lw.covariance_

    if method == CovarianceEstimator.OAS:
        oas = OAS(assume_centered=False)
        oas.fit(returns)
        return oas.covariance_

    if method == CovarianceEstimator.SHRINKAGE:
        trace = np.trace(sample_cov)
        target = np.eye(N) * trace / N
        return shrinkage_delta * target + (1 - shrinkage_delta) * sample_cov

    return sample_cov


def build_factor_covariance(
    returns: np.ndarray,
    factor_returns: np.ndarray,
    config: RiskModelConfig | None = None,
) -> FactorRiskModel:
    config = config or RiskModelConfig()
    T, N = returns.shape
    K = factor_returns.shape[1]

    factor_loadings = np.zeros((N, K))
    residuals = np.zeros((T, N))
    r_squared = np.zeros(N)

    for i in range(N):
        X = factor_returns
        y = returns[:, i]
        X_with_const = np.column_stack([np.ones(T), X])
        beta, _, _, _ = linalg.lstsq(X_with_const, y)
        factor_loadings[i, :] = beta[1:]

        y_pred = X_with_const @ beta
        residuals[:, i] = y - y_pred
        ss_res = np.sum(residuals[:, i] ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared[i] = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    factor_cov = np.cov(factor_returns, rowvar=False)
    specific_var = np.var(residuals, axis=0, ddof=1)
    specific_var = np.maximum(specific_var, 1e-8)

    total_cov = factor_loadings @ factor_cov @ factor_loadings.T
    np.fill_diagonal(total_cov, total_cov.diagonal() + specific_var)

    return FactorRiskModel(
        factor_loadings=factor_loadings,
        factor_cov=factor_cov,
        specific_var=specific_var,
        total_cov=total_cov,
        r_squared=r_squared,
        factor_names=[f"factor_{j}" for j in range(K)],
        asset_names=[f"asset_{i}" for i in range(N)],
    )


def apply_shrinkage(
    sample_cov: np.ndarray,
    target: np.ndarray | None = None,
    delta: float = 0.5,
) -> np.ndarray:
    if target is None:
        trace = np.trace(sample_cov)
        n = sample_cov.shape[0]
        target = np.eye(n) * trace / n

    return delta * target + (1 - delta) * sample_cov


def ewma_covariance(
    returns: np.ndarray,
    half_life: int = 60,
) -> np.ndarray:
    T, N = returns.shape
    weights = np.exp(-np.arange(T) / (half_life / np.log(2)))
    weights = weights[::-1]
    weights = weights / weights.sum()

    mean_ret = np.average(returns, axis=0, weights=weights)
    centered = returns - mean_ret
    return (centered.T * weights) @ centered



def nearest_positive_definite(
    matrix: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    B = (matrix + matrix.T) / 2
    _, s, V = linalg.svd(B)
    H = V.T @ np.diag(s) @ V
    A2 = (B + H) / 2
    A3 = (A2 + A2.T) / 2

    eigvals = linalg.eigvalsh(A3)
    if np.min(eigvals) >= -tol:
        return A3

    delta = -np.min(eigvals) + tol
    n = matrix.shape[0]
    return A3 + delta * np.eye(n)


def estimate_correlation(
    returns: np.ndarray,
    method: CovarianceEstimator = CovarianceEstimator.LEDOIT_WOLF,
) -> tuple[np.ndarray, np.ndarray]:
    cov = estimate_covariance(returns, method)
    vol = np.sqrt(np.diag(cov))
    vol = np.maximum(vol, 1e-8)
    corr = cov / np.outer(vol, vol)
    np.fill_diagonal(corr, 1.0)
    return corr, vol


__all__ = [
    "CovarianceEstimator",
    "RiskModelConfig",
    "FactorRiskModel",
    "estimate_covariance",
    "build_factor_covariance",
    "apply_shrinkage",
    "ewma_covariance",
    "nearest_positive_definite",
    "estimate_correlation",
]
