"""
多因子组合构建模块

支持多种加权方案：等权、ICIR加权、风险平价、均值-方差
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize


class WeightingScheme(Enum):
    """加权方案枚举"""
    EQUAL = "equal"
    ICIR = "icir"
    RISK_PARITY = "risk_parity"
    MEAN_VARIANCE = "mean_variance"
    MAX_SHARPE = "max_sharpe"
    MIN_VARIANCE = "min_variance"
    CUSTOM = "custom"


@dataclass
class PortfolioConfig:
    """组合构建配置"""
    weighting_scheme: WeightingScheme = WeightingScheme.EQUAL
    max_weight: float = 0.3
    min_weight: float = 0.0
    target_volatility: float = 0.15
    risk_aversion: float = 3.0
    use_shrinkage: bool = True
    shrinkage_delta: float = 0.5
    long_only: bool = True
    rebalance_freq: str = "M"
    transaction_cost: float = 0.001


@dataclass
class FactorInfo:
    """因子信息"""
    name: str
    values: np.ndarray
    icir: float = 0.0
    stability: float = 0.0
    turnover: float = 1.0
    crowding: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class FactorPortfolioBuilder:
    """多因子组合构建器"""

    def __init__(self, config: PortfolioConfig | None = None):
        self.config = config or PortfolioConfig()
        self.factors: list[FactorInfo] = []
        self.weights: np.ndarray | None = None
        self.cov_matrix: np.ndarray | None = None
        self.factor_returns: np.ndarray | None = None

    def add_factor(self, factor: FactorInfo):
        self.factors.append(factor)

    def add_factors(self, factors: list[FactorInfo]):
        self.factors.extend(factors)

    def set_factor_returns(self, returns: np.ndarray):
        self.factor_returns = returns

    def build(self, factor_panel: pd.DataFrame | None = None) -> np.ndarray:
        del factor_panel
        if not self.factors:
            raise ValueError("No factors added")

        n = len(self.factors)

        if self.config.weighting_scheme == WeightingScheme.EQUAL:
            self.weights = self._build_equal_weight(n)
        elif self.config.weighting_scheme == WeightingScheme.ICIR:
            self.weights = self._build_icir_weight()
        elif self.config.weighting_scheme == WeightingScheme.RISK_PARITY:
            self.weights = self._build_risk_parity()
        elif self.config.weighting_scheme == WeightingScheme.MEAN_VARIANCE:
            self.weights = self._build_mean_variance()
        elif self.config.weighting_scheme == WeightingScheme.MAX_SHARPE:
            self.weights = self._build_max_sharpe()
        elif self.config.weighting_scheme == WeightingScheme.MIN_VARIANCE:
            self.weights = self._build_min_variance()
        else:
            raise ValueError(f"Unknown weighting scheme: {self.config.weighting_scheme}")

        self.weights = self._apply_constraints(self.weights)
        return self.weights

    def _build_equal_weight(self, n: int) -> np.ndarray:
        return np.ones(n) / n

    def _build_icir_weight(self) -> np.ndarray:
        icirs = np.array([max(f.icir, 0) for f in self.factors])
        if icirs.sum() == 0:
            return np.ones(len(self.factors)) / len(self.factors)
        return icirs / icirs.sum()

    def _build_risk_parity(self) -> np.ndarray:
        if self.cov_matrix is None:
            self._estimate_covariance()

        n = len(self.factors)

        def risk_parity_objective(w):
            port_vol = np.sqrt(w @ self.cov_matrix @ w)
            mrc = (self.cov_matrix @ w) / port_vol
            rc = w * mrc
            target_rc = port_vol / n
            return np.sum((rc - target_rc) ** 2)

        w0 = np.ones(n) / n
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n

        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            risk_parity_objective, w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-10}
        )

        if result.success:
            return result.x
        return w0

    def _build_mean_variance(self) -> np.ndarray:
        if self.factor_returns is None:
            raise ValueError("Factor returns required for mean-variance optimization")

        if self.cov_matrix is None:
            self._estimate_covariance()

        n = len(self.factors)
        mu = np.mean(self.factor_returns, axis=0)

        def objective(w):
            return w @ self.cov_matrix @ w - self.config.risk_aversion * w @ mu

        w0 = np.ones(n) / n
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n

        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            objective, w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )

        if result.success:
            return result.x
        return w0

    def _build_max_sharpe(self) -> np.ndarray:
        if self.factor_returns is None:
            raise ValueError("Factor returns required for max Sharpe optimization")

        if self.cov_matrix is None:
            self._estimate_covariance()

        n = len(self.factors)
        mu = np.mean(self.factor_returns, axis=0)

        def neg_sharpe(w):
            port_ret = w @ mu
            port_vol = np.sqrt(w @ self.cov_matrix @ w)
            return -port_ret / port_vol if port_vol > 0 else 1e6

        w0 = np.ones(n) / n
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n

        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            neg_sharpe, w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )

        if result.success:
            return result.x
        return w0

    def _build_min_variance(self) -> np.ndarray:
        if self.cov_matrix is None:
            self._estimate_covariance()

        n = len(self.factors)

        def objective(w):
            return w @ self.cov_matrix @ w

        w0 = np.ones(n) / n
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n

        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            objective, w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )

        if result.success:
            return result.x
        return w0

    def _estimate_covariance(self):
        if self.factor_returns is not None:
            sample_cov = np.cov(self.factor_returns, rowvar=False)
        else:
            factor_matrix = np.column_stack([f.values.flatten() for f in self.factors])
            sample_cov = np.cov(factor_matrix, rowvar=False)

        if self.config.use_shrinkage:
            self.cov_matrix = self._shrink_covariance(sample_cov)
        else:
            self.cov_matrix = sample_cov

    def _shrink_covariance(self, sample_cov: np.ndarray) -> np.ndarray:
        n = sample_cov.shape[0]
        trace = np.trace(sample_cov)
        target = np.eye(n) * trace / n
        delta = self.config.shrinkage_delta
        return delta * target + (1 - delta) * sample_cov

    def _apply_constraints(self, weights: np.ndarray) -> np.ndarray:
        if self.config.long_only:
            weights = np.maximum(weights, 0)

        weights = np.clip(weights, self.config.min_weight, self.config.max_weight)

        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights = np.ones_like(weights) / len(weights)

        return weights

    def get_portfolio_stats(self) -> dict[str, Any]:
        if self.weights is None:
            return {}

        stats = {
            "weights": self.weights.tolist(),
            "factor_names": [f.name for f in self.factors],
            "num_factors": len(self.factors),
            "weighting_scheme": self.config.weighting_scheme.value,
            "max_weight": float(np.max(self.weights)),
            "min_weight": float(np.min(self.weights)),
            "weight_concentration": float(np.sum(self.weights ** 2)),
        }

        if self.factor_returns is not None and self.cov_matrix is not None:
            port_ret = self.weights @ np.mean(self.factor_returns, axis=0)
            port_vol = np.sqrt(self.weights @ self.cov_matrix @ self.weights)
            stats["expected_return"] = float(port_ret)
            stats["expected_volatility"] = float(port_vol)
            stats["sharpe_ratio"] = float(port_ret / port_vol) if port_vol > 0 else 0

        return stats


def build_equal_weight(n: int) -> np.ndarray:
    return np.ones(n) / n


def build_icir_weight(icirs: np.ndarray) -> np.ndarray:
    icirs = np.maximum(icirs, 0)
    return icirs / icirs.sum() if icirs.sum() > 0 else np.ones_like(icirs) / len(icirs)


def build_risk_parity(cov_matrix: np.ndarray,
                      min_weight: float = 0.0,
                      max_weight: float = 1.0,
                      long_only: bool = True) -> np.ndarray:
    config = PortfolioConfig(
        weighting_scheme=WeightingScheme.RISK_PARITY,
        min_weight=min_weight,
        max_weight=max_weight,
        long_only=long_only,
    )
    builder = FactorPortfolioBuilder(config)
    builder.cov_matrix = cov_matrix
    builder.factors = [FactorInfo(name=f"f{i}", values=np.array([])) for i in range(cov_matrix.shape[0])]
    return builder._build_risk_parity()


def build_mean_variance(mu: np.ndarray,
                        cov_matrix: np.ndarray,
                        risk_aversion: float = 3.0,
                        min_weight: float = 0.0,
                        max_weight: float = 1.0,
                        long_only: bool = True) -> np.ndarray:
    config = PortfolioConfig(
        weighting_scheme=WeightingScheme.MEAN_VARIANCE,
        risk_aversion=risk_aversion,
        min_weight=min_weight,
        max_weight=max_weight,
        long_only=long_only,
    )
    builder = FactorPortfolioBuilder(config)
    builder.cov_matrix = cov_matrix
    builder.factor_returns = np.random.randn(100, len(mu)) * 0.01 + mu
    builder.factors = [FactorInfo(name=f"f{i}", values=np.array([])) for i in range(len(mu))]
    return builder._build_mean_variance()


__all__ = [
    "WeightingScheme",
    "PortfolioConfig",
    "FactorInfo",
    "FactorPortfolioBuilder",
    "build_equal_weight",
    "build_icir_weight",
    "build_risk_parity",
    "build_mean_variance",
]
