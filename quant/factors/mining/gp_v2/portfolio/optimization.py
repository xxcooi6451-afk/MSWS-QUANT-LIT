"""
投资组合优化模块

提供风险平价、均值-方差、最大夏普、最小方差优化
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy import optimize


class OptimizationObjective(Enum):
    """优化目标"""
    MAX_SHARPE = "max_sharpe"
    MIN_VARIANCE = "min_variance"
    RISK_PARITY = "risk_parity"
    MEAN_VARIANCE = "mean_variance"
    MAX_RETURN = "max_return"
    MIN_CVAR = "min_cvar"
    CUSTOM = "custom"


@dataclass
class OptimizationConfig:
    """优化配置"""
    objective: OptimizationObjective = OptimizationObjective.MAX_SHARPE
    risk_aversion: float = 3.0
    max_weight: float = 0.3
    min_weight: float = 0.0
    long_only: bool = True
    target_return: float | None = None
    target_volatility: float | None = None
    max_turnover: float = 1.0
    transaction_cost: float = 0.001
    risk_budget: np.ndarray | None = None
    cov_shrinkage: float = 0.0
    solver: str = "SLSQP"
    max_iter: int = 1000
    ftol: float = 1e-9


@dataclass
class OptimizationResult:
    """优化结果"""
    weights: np.ndarray
    objective_value: float
    expected_return: float
    expected_volatility: float
    sharpe_ratio: float
    success: bool
    message: str
    iterations: int
    metadata: dict[str, Any] = field(default_factory=dict)


class PortfolioOptimizer:
    """投资组合优化器"""

    def __init__(self, config: OptimizationConfig | None = None):
        self.config = config or OptimizationConfig()
        self.weights: np.ndarray | None = None
        self.result: OptimizationResult | None = None

    def optimize(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        current_weights: np.ndarray | None = None,
    ) -> OptimizationResult:
        del current_weights
        self._validate_inputs(expected_returns, cov_matrix)

        if self.config.objective == OptimizationObjective.MAX_SHARPE:
            self.result = self._max_sharpe(expected_returns, cov_matrix)
        elif self.config.objective == OptimizationObjective.MIN_VARIANCE:
            self.result = self._min_variance(expected_returns, cov_matrix)
        elif self.config.objective == OptimizationObjective.RISK_PARITY:
            self.result = self._risk_parity(expected_returns, cov_matrix)
        elif self.config.objective == OptimizationObjective.MEAN_VARIANCE:
            self.result = self._mean_variance(expected_returns, cov_matrix)
        elif self.config.objective == OptimizationObjective.MAX_RETURN:
            self.result = self._max_return(expected_returns, cov_matrix)
        else:
            raise ValueError(f"Unknown objective: {self.config.objective}")

        self.weights = self.result.weights
        return self.result

    def _validate_inputs(self, mu: np.ndarray, cov: np.ndarray):
        n = len(mu)
        if cov.shape != (n, n):
            raise ValueError(f"Covariance matrix shape {cov.shape} doesn't match returns {mu.shape}")
        if not np.allclose(cov, cov.T):
            raise ValueError("Covariance matrix must be symmetric")
        eigvals = np.linalg.eigvalsh(cov)
        if np.min(eigvals) < -1e-8:
            print("Warning: Covariance matrix is not positive definite")

    def _max_sharpe(self, mu: np.ndarray, cov: np.ndarray) -> OptimizationResult:
        n = len(mu)

        def neg_sharpe(w):
            port_ret = w @ mu
            port_vol = np.sqrt(w @ cov @ w)
            return -port_ret / port_vol if port_vol > 0 else 1e6

        return self._optimize_base(n, neg_sharpe, mu, cov)

    def _min_variance(self, mu: np.ndarray, cov: np.ndarray) -> OptimizationResult:
        n = len(mu)

        def objective(w):
            return w @ cov @ w

        return self._optimize_base(n, objective, mu, cov)

    def _risk_parity(self, mu: np.ndarray, cov: np.ndarray) -> OptimizationResult:
        n = len(mu)

        def risk_parity_objective(w):
            port_vol = np.sqrt(w @ cov @ w)
            mrc = (cov @ w) / port_vol
            rc = w * mrc
            target_rc = port_vol / n
            return np.sum((rc - target_rc) ** 2)

        return self._optimize_base(n, risk_parity_objective, mu, cov)

    def _mean_variance(self, mu: np.ndarray, cov: np.ndarray) -> OptimizationResult:
        n = len(mu)

        def objective(w):
            return w @ cov @ w - self.config.risk_aversion * w @ mu

        return self._optimize_base(n, objective, mu, cov)

    def _max_return(self, mu: np.ndarray, cov: np.ndarray) -> OptimizationResult:
        n = len(mu)

        def neg_return(w):
            return -w @ mu

        return self._optimize_base(n, neg_return, mu, cov)

    def _optimize_base(
        self,
        n: int,
        objective_func: Callable,
        mu: np.ndarray,
        cov: np.ndarray,
    ) -> OptimizationResult:
        w0 = np.ones(n) / n

        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]

        if self.config.target_return is not None:
            constraints.append({'type': 'eq', 'fun': lambda w: w @ mu - self.config.target_return})

        bounds = [(self.config.min_weight, self.config.max_weight)] * n
        if self.config.long_only:
            bounds = [(max(0, self.config.min_weight), self.config.max_weight)] * n

        result = optimize.minimize(
            objective_func, w0,
            method=self.config.solver,
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': self.config.max_iter, 'ftol': self.config.ftol}
        )

        weights = result.x if result.success else w0

        port_ret = weights @ mu
        port_vol = np.sqrt(weights @ cov @ weights)
        sharpe = port_ret / port_vol if port_vol > 0 else 0

        return OptimizationResult(
            weights=weights,
            objective_value=result.fun,
            expected_return=float(port_ret),
            expected_volatility=float(port_vol),
            sharpe_ratio=float(sharpe),
            success=result.success,
            message=result.message,
            iterations=result.nit if hasattr(result, 'nit') else 0,
        )


def optimize_portfolio(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    objective: OptimizationObjective = OptimizationObjective.MAX_SHARPE,
    config: OptimizationConfig | None = None,
) -> OptimizationResult:
    config = config or OptimizationConfig()
    config.objective = objective
    optimizer = PortfolioOptimizer(config)
    return optimizer.optimize(expected_returns, cov_matrix)


def risk_parity_optimization(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    config: OptimizationConfig | None = None,
) -> OptimizationResult:
    config = config or OptimizationConfig()
    config.objective = OptimizationObjective.RISK_PARITY
    return optimize_portfolio(expected_returns, cov_matrix, OptimizationObjective.RISK_PARITY, config)


def mean_variance_optimization(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_aversion: float = 3.0,
    config: OptimizationConfig | None = None,
) -> OptimizationResult:
    config = config or OptimizationConfig()
    config.objective = OptimizationObjective.MEAN_VARIANCE
    config.risk_aversion = risk_aversion
    return optimize_portfolio(expected_returns, cov_matrix, OptimizationObjective.MEAN_VARIANCE, config)


def max_sharpe_optimization(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    config: OptimizationConfig | None = None,
) -> OptimizationResult:
    return optimize_portfolio(expected_returns, cov_matrix, OptimizationObjective.MAX_SHARPE, config)


def min_variance_optimization(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    config: OptimizationConfig | None = None,
) -> OptimizationResult:
    return optimize_portfolio(expected_returns, cov_matrix, OptimizationObjective.MIN_VARIANCE, config)


__all__ = [
    "OptimizationObjective",
    "OptimizationConfig",
    "OptimizationResult",
    "PortfolioOptimizer",
    "optimize_portfolio",
    "risk_parity_optimization",
    "mean_variance_optimization",
    "max_sharpe_optimization",
    "min_variance_optimization",
]
