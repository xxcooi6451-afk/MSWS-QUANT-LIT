""""Risk Metrics: VaR, CVaR, Monte Carlo Simulation, Stress Testing.

Reference:
- Jorion - Value at Risk
- Qlib risk module
- Basel III stress testing framework
Provides portfolio and factor-level risk analytics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class VaRResult:
    """Value at Risk result."""
    confidence_level: float
    var_value: float          # Positive number (loss)
    cvar_value: float         # Conditional VaR (Expected Shortfall)
    method: str               # 'historical', 'parametric', 'monte_carlo'
    observations: int
    worst_loss: float
    best_gain: float


@dataclass(frozen=True)
class StressTestResult:
    """Stress test result."""
    scenario_name: str
    portfolio_return: float
    max_drawdown: float
    var_breach: bool
    factor_shocks: dict[str, float]
    details: dict


@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo simulation result."""
    mean_return: float
    std_return: float
    var_95: float
    cvar_95: float
    percentile_5: float
    percentile_95: float
    prob_loss: float
    prob_gain_10pct: float
    paths: int
    simulated_returns: np.ndarray


def compute_historical_var(
    returns: pd.Series,
    confidence: float = 0.95,
) -> VaRResult:
    """Compute Historical VaR and CVaR (Expected Shortfall).

    Args:
        returns: Historical return series.
        confidence: Confidence level (e.g., 0.95 for 95% VaR).

    Returns:
        VaRResult with VaR and CVaR values.
    """
    clean_returns = returns.dropna()
    if len(clean_returns) < 30:
        return VaRResult(
            confidence_level=confidence,
            var_value=0.0,
            cvar_value=0.0,
            method='historical',
            observations=len(clean_returns),
            worst_loss=0.0,
            best_gain=0.0,
        )

    # VaR: percentile of loss distribution (negative returns = losses)
    alpha = 1 - confidence
    var_threshold = np.percentile(clean_returns, alpha * 100)
    var_value = -var_threshold  # Positive = loss

    # CVaR (Expected Shortfall): mean of returns below VaR threshold
    tail_returns = clean_returns[clean_returns <= var_threshold]
    cvar_value = -tail_returns.mean() if len(tail_returns) > 0 else var_value

    return VaRResult(
        confidence_level=confidence,
        var_value=float(var_value),
        cvar_value=float(cvar_value),
        method='historical',
        observations=len(clean_returns),
        worst_loss=float(-clean_returns.min()),
        best_gain=float(clean_returns.max()),
    )


def compute_parametric_var(
    returns: pd.Series,
    confidence: float = 0.95,
    distribution: str = 'normal',  # 'normal', 't'
) -> VaRResult:
    """Compute Parametric VaR assuming normal or t-distribution.

    Args:
        returns: Historical return series.
        confidence: Confidence level.
        distribution: 'normal' or 't' (Student's t with fitted df).

    Returns:
        VaRResult.
    """
    clean_returns = returns.dropna()
    if len(clean_returns) < 30:
        return VaRResult(
            confidence_level=confidence,
            var_value=0.0,
            cvar_value=0.0,
            method=f'parametric_{distribution}',
            observations=len(clean_returns),
            worst_loss=0.0,
            best_gain=0.0,
        )

    mu = clean_returns.mean()
    sigma = clean_returns.std(ddof=1)

    if distribution == 't':
        # Fit t-distribution degrees of freedom
        from scipy.stats import t as t_dist
        df, loc, scale = t_dist.fit(clean_returns)
        z = t_dist.ppf(1 - confidence, df)
        var_threshold = loc + scale * z
        # CVaR for t-distribution
        cvar_threshold = (df + z**2) / (df - 1) * scale * t_dist.pdf(z, df) / confidence + loc
    else:
        z = stats.norm.ppf(1 - confidence)
        var_threshold = mu + sigma * z
        # CVaR for normal
        cvar_threshold = mu - sigma * stats.norm.pdf(z) / (1 - confidence)

    var_value = -var_threshold
    cvar_value = -cvar_threshold

    return VaRResult(
        confidence_level=confidence,
        var_value=float(var_value),
        cvar_value=float(cvar_value),
        method=f'parametric_{distribution}',
        observations=len(clean_returns),
        worst_loss=float(-clean_returns.min()),
        best_gain=float(clean_returns.max()),
    )


def compute_monte_carlo_var(
    returns: pd.Series,
    n_paths: int = 10000,
    confidence: float = 0.95,
    time_horizon: int = 1,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Monte Carlo VaR simulation with correlated returns.

    Args:
        returns: Historical return series (or multi-factor returns DataFrame).
        n_paths: Number of simulation paths.
        confidence: Confidence level for VaR.
        time_horizon: Holding period in days.
        seed: Random seed for reproducibility.

    Returns:
        MonteCarloResult with simulated distribution.
    """
    if seed is not None:
        np.random.seed(seed)

    if isinstance(returns, pd.DataFrame):
        # Multi-asset: use covariance matrix
        clean = returns.dropna()
        mu = clean.mean().values
        cov = clean.cov().values
        n_assets = len(mu)

        # Cholesky decomposition for correlated sampling
        L = np.linalg.cholesky(cov + 1e-8 * np.eye(n_assets))

        simulated = np.zeros((n_paths, n_assets))
        for i in range(n_paths):
            z = np.random.randn(n_assets)
            simulated[i] = mu * time_horizon + np.sqrt(time_horizon) * (L @ z)

        # Portfolio returns (equal weight by default)
        weights = np.ones(n_assets) / n_assets
        portfolio_returns = simulated @ weights
    else:
        # Single asset/factor
        clean = returns.dropna()
        mu = clean.mean()
        sigma = clean.std(ddof=1)

        # Generate log-normal paths
        z = np.random.randn(n_paths)
        portfolio_returns = mu * time_horizon + sigma * np.sqrt(time_horizon) * z

    alpha = 1 - confidence
    var_95 = -np.percentile(portfolio_returns, alpha * 100)

    # CVaR
    tail = portfolio_returns[portfolio_returns <= -var_95]
    cvar_95 = -tail.mean() if len(tail) > 0 else var_95

    return MonteCarloResult(
        mean_return=float(portfolio_returns.mean()),
        std_return=float(portfolio_returns.std()),
        var_95=float(var_95),
        cvar_95=float(cvar_95),
        percentile_5=float(np.percentile(portfolio_returns, 5)),
        percentile_95=float(np.percentile(portfolio_returns, 95)),
        prob_loss=float((portfolio_returns < 0).mean()),
        prob_gain_10pct=float((portfolio_returns > 0.10).mean()),
        paths=n_paths,
        simulated_returns=portfolio_returns,
    )


def run_stress_test(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    scenarios: dict[str, dict[str, float]] | None = None,
) -> list[StressTestResult]:
    """Run stress tests on portfolio using factor model.

    Args:
        portfolio_returns: Historical portfolio returns.
        factor_returns: Factor returns (dates x factors).
        scenarios: Dict of scenario_name -> {factor: shock_magnitude}.
            e.g., {'2008_crisis': {'mkt': -0.50, 'value': -0.30},
                   'covid_crash': {'mkt': -0.35, 'vol': 2.0}}

    Returns:
        List of StressTestResult for each scenario.
    """
    if scenarios is None:
        # Default standard scenarios
        factors = factor_returns.columns.tolist()
        scenarios = {
            'market_crash_-20%': dict.fromkeys(factors, -0.2),
            'market_crash_-30%': dict.fromkeys(factors, -0.3),
            'vol_spike_2x': {f: 2.0 if 'vol' in f.lower() else 0.0 for f in factors},
            'liquidity_crisis': {f: -0.15 for f in factors if 'liq' in f.lower() or 'turn' in f.lower()},
        }

    # Estimate factor model: portfolio_return = alpha + sum(beta_i * factor_i) + epsilon
    common_dates = portfolio_returns.index.intersection(factor_returns.index)
    if len(common_dates) < 60:
        return []

    y = portfolio_returns.loc[common_dates].values
    X = factor_returns.loc[common_dates].values
    X_with_const = np.column_stack([np.ones(len(X)), X])

    # OLS
    try:
        beta_full = np.linalg.lstsq(X_with_const, y, rcond=None)[0]
        alpha = beta_full[0]
        betas = beta_full[1:]
    except np.linalg.LinAlgError:
        return []

    factor_names = factor_returns.columns.tolist()
    results = []

    for scenario_name, shocks in scenarios.items():
        # Apply shocks
        factor_shocks = np.array([shocks.get(f, 0.0) for f in factor_names])
        portfolio_shock = float(np.dot(betas, factor_shocks))

        # Simulate stressed returns
        stressed_returns = portfolio_returns + portfolio_shock

        # Compute metrics
        max_dd = compute_max_drawdown(stressed_returns)

        # VaR breach check
        var_result = compute_historical_var(stressed_returns, 0.95)
        actual_loss = -stressed_returns.min() if len(stressed_returns) > 0 else 0
        var_breach = _bool_to_python(actual_loss > var_result.var_value)

        results.append(StressTestResult(
            scenario_name=scenario_name,
            portfolio_return=float(portfolio_shock),
            max_drawdown=float(max_dd),
            var_breach=var_breach,
            factor_shocks=shocks,
            details={
                'alpha': float(alpha),
                'betas': dict(zip(factor_names, betas.tolist(), strict=False)),
                'portfolio_var_95': var_result.var_value,
                'portfolio_cvar_95': var_result.cvar_value,
            },
        ))

    return results


def compute_max_drawdown(returns: pd.Series) -> float:
    """Compute maximum drawdown from return series."""
    if isinstance(returns, pd.Series):
        cumulative = (1 + returns).cumprod()
    else:
        cumulative = np.cumprod(1 + np.array(returns))
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max
    return float(-drawdown.min())


def _bool_to_python(b):
    """Convert numpy bool to Python bool."""
    if isinstance(b, np.bool_):
        return bool(b)
    return b


def compute_factor_var(
    factor_panel: pd.DataFrame,
    confidence: float = 0.95,
) -> dict[str, VaRResult]:
    """Compute VaR for each factor in the panel."""
    results = {}
    for col in factor_panel.columns:
        factor_returns = factor_panel[col].pct_change().dropna()
        if len(factor_returns) > 30:
            results[col] = compute_historical_var(factor_returns, confidence)
    return results


def compute_portfolio_var(
    weights: dict[str, float],
    returns_panel: pd.DataFrame,
    confidence: float = 0.95,
    method: str = 'historical',
) -> VaRResult:
    """Compute portfolio VaR given weights and return panel."""
    # Align
    list(weights.keys())
    weights_array = np.array([weights.get(s, 0.0) for s in returns_panel.columns])
    weights_array = weights_array / weights_array.sum() if weights_array.sum() > 0 else np.ones(len(weights_array)) / len(weights_array)

    portfolio_returns = (returns_panel * weights_array).sum(axis=1)

    if method == 'historical':
        return compute_historical_var(portfolio_returns, confidence)
    if method == 'parametric':
        return compute_parametric_var(portfolio_returns, confidence)
    if method == 'monte_carlo':
        mc = compute_monte_carlo_var(portfolio_returns, confidence=confidence)
        return VaRResult(
            confidence_level=confidence,
            var_value=mc.var_95,
            cvar_value=mc.cvar_95,
            method='monte_carlo',
            observations=mc.paths,
            worst_loss=-mc.simulated_returns.min(),
            best_gain=mc.simulated_returns.max(),
        )
    raise ValueError(f"Unknown method: {method}")
