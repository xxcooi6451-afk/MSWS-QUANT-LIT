"""
GP v2.0 多因子组合模块

提供多因子组合构建、风险模型、优化算法和回测功能
"""

from .backtest import (
    BacktestFrequency,
    PortfolioBacktestConfig,
    PortfolioBacktester,
    PortfolioBacktestResult,
    run_portfolio_backtest,
)
from .construction import (
    FactorPortfolioBuilder,
    PortfolioConfig,
    WeightingScheme,
    build_equal_weight,
    build_icir_weight,
    build_mean_variance,
    build_risk_parity,
)
from .evaluation import (
    PortfolioMetrics,
    alpha,
    beta,
    calculate_portfolio_metrics,
    calmar_ratio,
    gain_to_pain_ratio,
    information_ratio,
    jensen_alpha,
    max_drawdown,
    omega_ratio,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    tail_ratio,
    treynor_ratio,
    win_rate,
)
from .optimization import (
    OptimizationConfig,
    OptimizationObjective,
    OptimizationResult,
    PortfolioOptimizer,
    max_sharpe_optimization,
    mean_variance_optimization,
    min_variance_optimization,
    optimize_portfolio,
    risk_parity_optimization,
)
from .risk_model import (
    CovarianceEstimator,
    FactorRiskModel,
    RiskModelConfig,
    apply_shrinkage,
    build_factor_covariance,
    estimate_correlation,
    estimate_covariance,
    ewma_covariance,
    nearest_positive_definite,
)

__all__ = [
    # construction
    "FactorPortfolioBuilder",
    "PortfolioConfig",
    "WeightingScheme",
    "build_equal_weight",
    "build_icir_weight",
    "build_risk_parity",
    "build_mean_variance",
    # risk_model
    "RiskModelConfig",
    "CovarianceEstimator",
    "FactorRiskModel",
    "estimate_covariance",
    "build_factor_covariance",
    "apply_shrinkage",
    "ewma_covariance",
    "nearest_positive_definite",
    "estimate_correlation",
    # optimization
    "OptimizationConfig",
    "OptimizationObjective",
    "OptimizationResult",
    "PortfolioOptimizer",
    "optimize_portfolio",
    "risk_parity_optimization",
    "mean_variance_optimization",
    "max_sharpe_optimization",
    "min_variance_optimization",
    # backtest
    "BacktestFrequency",
    "PortfolioBacktestConfig",
    "PortfolioBacktestResult",
    "PortfolioBacktester",
    "run_portfolio_backtest",
    # evaluation
    "PortfolioMetrics",
    "calculate_portfolio_metrics",
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "max_drawdown",
    "information_ratio",
    "beta",
    "alpha",
    "treynor_ratio",
    "jensen_alpha",
    "omega_ratio",
    "tail_ratio",
    "gain_to_pain_ratio",
    "profit_factor",
    "win_rate",
]
