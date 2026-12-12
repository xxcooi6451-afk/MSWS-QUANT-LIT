"""VaR/CVaR Risk Engine.

Value at Risk (VaR) and Conditional VaR (CVaR) computation:
  - Historical simulation VaR
  - Parametric VaR (normal, t-distribution)
  - Monte Carlo VaR
  - CVaR (Expected Shortfall)
  - Component VaR (marginal risk contributions)
  - Rolling window backtesting (Kupiec, Christoffersen tests)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


class VaRMethod(StrEnum):
    """VaR computation methods."""
    HISTORICAL = "historical"
    PARAMETRIC_NORMAL = "parametric_normal"
    PARAMETRIC_T = "parametric_t"
    MONTE_CARLO = "monte_carlo"
    CORNISH_FISHER = "cornish_fisher"


@dataclass
class VaRResult:
    """Result of VaR/CVaR computation."""
    var: float                          # Value at Risk (positive number)
    cvar: float                         # Conditional VaR / Expected Shortfall
    confidence_level: float             # e.g., 0.95, 0.99
    method: VaRMethod
    horizon: int                        # Holding period in days
    portfolio_value: float
    component_var: dict[str, float] | None = None  # Per-position VaR contribution
    backtest_results: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def var_amount(self) -> float:
        """VaR as monetary amount."""
        return self.portfolio_value * self.var

    @property
    def cvar_amount(self) -> float:
        """CVaR as monetary amount."""
        return self.portfolio_value * self.cvar


@dataclass
class BacktestResult:
    """VaR backtesting results."""
    method: str
    confidence_level: float
    n_observations: int
    n_exceptions: int
    exception_rate: float
    kupiec_pf_pvalue: float             # Proportion of Failures test
    kupiec_pof_pvalue: float            # Probability of Failure test
    christoffersen_pvalue: float        # Independence test
    traffic_light: str                  # GREEN/YELLOW/RED (Basel)


class VaREngine:
    """VaR/CVaR computation engine."""

    def __init__(
        self,
        portfolio_returns: pd.Series,
        position_weights: dict[str, float] | None = None,
        asset_returns: pd.DataFrame | None = None,
    ):
        """
        Args:
            portfolio_returns: Daily portfolio returns
            position_weights: Dict of position weights (for component VaR)
            asset_returns: Daily returns of individual assets (for component VaR)
        """
        self.portfolio_returns = portfolio_returns.dropna()
        self.position_weights = position_weights or {}
        self.asset_returns = asset_returns

    def compute_var(
        self,
        confidence_level: float = 0.95,
        horizon: int = 1,
        method: VaRMethod = VaRMethod.HISTORICAL,
        portfolio_value: float = 1_000_000,
        n_simulations: int = 100_000,
    ) -> VaRResult:
        """Compute VaR and CVaR.

        Args:
            confidence_level: Confidence level (e.g., 0.95, 0.99)
            horizon: Holding period in days
            method: VaR computation method
            portfolio_value: Current portfolio value
            n_simulations: Number of simulations for Monte Carlo

        Returns:
            VaRResult with VaR, CVaR, and metadata
        """
        alpha = 1 - confidence_level
        returns = self.portfolio_returns

        # Scale to horizon
        scaled_returns = returns * np.sqrt(horizon) if horizon > 1 else returns

        if method == VaRMethod.HISTORICAL:
            var, cvar = self._historical_var(scaled_returns, alpha)
        elif method == VaRMethod.PARAMETRIC_NORMAL:
            var, cvar = self._parametric_normal_var(scaled_returns, alpha)
        elif method == VaRMethod.PARAMETRIC_T:
            var, cvar = self._parametric_t_var(scaled_returns, alpha)
        elif method == VaRMethod.CORNISH_FISHER:
            var, cvar = self._cornish_fisher_var(scaled_returns, alpha)
        elif method == VaRMethod.MONTE_CARLO:
            var, cvar = self._monte_carlo_var(returns, alpha, horizon, n_simulations)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Component VaR if position data available
        component_var = None
        if self.position_weights and self.asset_returns is not None:
            component_var = self._compute_component_var(
                confidence_level, horizon, method, var
            )

        return VaRResult(
            var=var,
            cvar=cvar,
            confidence_level=confidence_level,
            method=method,
            horizon=horizon,
            portfolio_value=portfolio_value,
            component_var=component_var,
            metadata={
                "mean_return": float(returns.mean()),
                "std_return": float(returns.std()),
                "skewness": float(stats.skew(returns)),
                "kurtosis": float(stats.kurtosis(returns)),
                "n_observations": len(returns),
            }
        )

    def _historical_var(self, returns: pd.Series, alpha: float) -> tuple[float, float]:
        """Historical simulation VaR."""
        var = -np.percentile(returns, alpha * 100)
        cvar = -returns[returns <= -var].mean() if (returns <= -var).any() else var
        return float(var), float(cvar)

    def _parametric_normal_var(self, returns: pd.Series, alpha: float) -> tuple[float, float]:
        """Parametric VaR assuming normal distribution."""
        mean = returns.mean()
        std = returns.std()
        # Lower-tail quantile (z < 0); VaR is the positive loss magnitude.
        z = stats.norm.ppf(alpha)
        var = -(mean + z * std)
        # CVaR for normal: -mean + std * phi(z) / alpha
        phi_z = stats.norm.pdf(z)
        cvar = -(mean - std * phi_z / alpha)
        return float(var), float(cvar)

    def _parametric_t_var(self, returns: pd.Series, alpha: float) -> tuple[float, float]:
        """Parametric VaR assuming t-distribution."""
        # Fit t-distribution
        params = stats.t.fit(returns)
        df, loc, scale = params
        # Lower-tail critical value (negative).
        t_crit = stats.t.ppf(alpha, df)
        var = -(loc + t_crit * scale)
        # CVaR for t-distribution
        # Using numerical integration
        cvar = self._t_cvar(alpha, df, loc, scale)
        return float(var), float(cvar)

    def _t_cvar(self, alpha: float, df: float, loc: float, scale: float) -> float:
        """Expected Shortfall for t-distribution."""
        from scipy import integrate

        def integrand(x):
            return x * stats.t.pdf(x, df, loc, scale)

        # Lower-tail quantile, then integrate the loss beyond it.
        quantile = loc + stats.t.ppf(alpha, df) * scale
        tail_expectation, _ = integrate.quad(integrand, -np.inf, quantile)
        cvar = -tail_expectation / alpha
        return float(cvar)

    def _cornish_fisher_var(self, returns: pd.Series, alpha: float) -> tuple[float, float]:
        """Cornish-Fisher expansion VaR (adjusts for skew/kurtosis)."""
        z = stats.norm.ppf(alpha)
        skew = stats.skew(returns)
        kurt = stats.kurtosis(returns)

        # Cornish-Fisher adjustment
        z_cf = z + (z**2 - 1) * skew / 6 + (z**3 - 3*z) * kurt / 24 - (2*z**3 - 5*z) * skew**2 / 36

        mean = returns.mean()
        std = returns.std()
        var = -(mean + z_cf * std)
        # Approximate CVaR
        cvar = var * 1.2  # Rough approximation
        return float(var), float(cvar)

    def _monte_carlo_var(
        self, returns: pd.Series, alpha: float, horizon: int, n_simulations: int
    ) -> tuple[float, float]:
        """Monte Carlo VaR."""
        mean = returns.mean()
        std = returns.std()

        # Simulate horizon-period returns
        simulated = np.random.normal(mean, std, (n_simulations, horizon))
        portfolio_returns = simulated.sum(axis=1)

        var = -np.percentile(portfolio_returns, alpha * 100)
        cvar = -portfolio_returns[portfolio_returns <= -var].mean()
        return float(var), float(cvar)

    def _compute_component_var(
        self,
        confidence_level: float,
        horizon: int,
        method: VaRMethod,
        portfolio_var: float,
    ) -> dict[str, float]:
        """Compute component VaR (marginal risk contributions)."""
        del confidence_level, method
        if not self.position_weights or self.asset_returns is None:
            return {}

        # Align data
        common_dates = self.portfolio_returns.index.intersection(self.asset_returns.index)
        p_returns = self.portfolio_returns.loc[common_dates]
        a_returns = self.asset_returns.loc[common_dates]

        # Scale to horizon
        if horizon > 1:
            p_returns = p_returns * np.sqrt(horizon)
            a_returns = a_returns * np.sqrt(horizon)

        # Compute betas (covariance with portfolio / portfolio variance)
        port_var = p_returns.var()
        if port_var == 0:
            return dict.fromkeys(self.position_weights.keys(), 0.0)

        betas = {}
        for asset in self.position_weights:
            if asset in a_returns.columns:
                cov = a_returns[asset].cov(p_returns)
                betas[asset] = cov / port_var
            else:
                betas[asset] = 0.0

        # Component VaR = weight * beta * portfolio VaR
        component_var = {}
        for asset, weight in self.position_weights.items():
            component_var[asset] = weight * betas.get(asset, 0) * portfolio_var

        return component_var

    def backtest(
        self,
        confidence_level: float = 0.95,
        horizon: int = 1,
        method: VaRMethod = VaRMethod.HISTORICAL,
        window: int = 250,
    ) -> BacktestResult:
        """Backtest VaR model using rolling window.

        Args:
            confidence_level: VaR confidence level
            horizon: Holding period
            method: VaR method to backtest
            window: Rolling window size

        Returns:
            BacktestResult with exception counts and test statistics
        """
        del horizon
        returns = self.portfolio_returns
        alpha = 1 - confidence_level

        exceptions = []
        var_series = []

        for i in range(window, len(returns)):
            train_returns = returns.iloc[i - window:i]
            actual_return = returns.iloc[i]

            # Compute VaR on training window
            if method == VaRMethod.HISTORICAL:
                var = -np.percentile(train_returns, alpha * 100)
            elif method == VaRMethod.PARAMETRIC_NORMAL:
                mean = train_returns.mean()
                std = train_returns.std()
                z = stats.norm.ppf(1 - alpha)
                var = -(mean + z * std)
            else:
                continue

            var_series.append(var)
            exceptions.append(1 if actual_return < -var else 0)

        if not exceptions:
            return BacktestResult(
                method=method.value,
                confidence_level=confidence_level,
                n_observations=0,
                n_exceptions=0,
                exception_rate=0.0,
                kupiec_pf_pvalue=1.0,
                kupiec_pof_pvalue=1.0,
                christoffersen_pvalue=1.0,
                traffic_light="GREEN",
            )

        n_obs = len(exceptions)
        n_exc = sum(exceptions)
        exc_rate = n_exc / n_obs

        # Kupiec POF evaluates exception-rate likelihood.
        if n_exc > 0 and n_exc < n_obs:
            p = exc_rate
            lr_pof = -2 * (
                (n_obs - n_exc) * np.log((1 - alpha) / (1 - p))
                + n_exc * np.log(alpha / p)
            )
            kupiec_pof_pvalue = 1 - stats.chi2.cdf(lr_pof, 1)
        else:
            kupiec_pof_pvalue = 1.0

        # Kupiec TUFF (Time Until First Failure) test
        if n_exc > 0:
            first_exc = exceptions.index(1) + 1
            lr_tuff = -2 * np.log((1 - alpha)**(first_exc - 1) * alpha)
            kupiec_pf_pvalue = 1 - stats.chi2.cdf(lr_tuff, 1)
        else:
            kupiec_pf_pvalue = 1.0

        # Christoffersen Independence test
        # Markov chain test for exception clustering
        n00 = n01 = n10 = n11 = 0
        for i in range(1, len(exceptions)):
            if exceptions[i-1] == 0 and exceptions[i] == 0:
                n00 += 1
            elif exceptions[i-1] == 0 and exceptions[i] == 1:
                n01 += 1
            elif exceptions[i-1] == 1 and exceptions[i] == 0:
                n10 += 1
            elif exceptions[i-1] == 1 and exceptions[i] == 1:
                n11 += 1

        if n01 + n11 > 0 and n00 + n10 > 0:
            p01 = n01 / (n00 + n01)
            p11 = n11 / (n10 + n11)
            p = (n01 + n11) / (n00 + n01 + n10 + n11)

            lr_cc = -2 * (
                (n00 + n10) * np.log((1 - p) / (1 - p01)) if p01 < 1 else 0
                + (n01 + n11) * np.log(p / p11) if p11 > 0 else 0
                + n00 * np.log((1 - p01) / (1 - p)) if p01 < 1 else 0
                + n10 * np.log(p11 / p) if p11 > 0 else 0
            )
            # Simplified: use formula
            if p01 > 0 and p01 < 1 and p11 > 0 and p11 < 1:
                lr_cc = 2 * (
                    n00 * np.log((1 - p01) / (1 - p))
                    + n01 * np.log(p01 / p)
                    + n10 * np.log((1 - p11) / (1 - p))
                    + n11 * np.log(p11 / p)
                )
                christoffersen_pvalue = 1 - stats.chi2.cdf(lr_cc, 1)
            else:
                christoffersen_pvalue = 1.0
        else:
            christoffersen_pvalue = 1.0

        # Traffic light (Basel)
        if n_exc / n_obs <= alpha * 1.5:
            traffic_light = "GREEN"
        elif n_exc / n_obs <= alpha * 2.0:
            traffic_light = "YELLOW"
        else:
            traffic_light = "RED"

        return BacktestResult(
            method=method.value,
            confidence_level=confidence_level,
            n_observations=n_obs,
            n_exceptions=n_exc,
            exception_rate=exc_rate,
            kupiec_pf_pvalue=kupiec_pf_pvalue,
            kupiec_pof_pvalue=kupiec_pof_pvalue,
            christoffersen_pvalue=christoffersen_pvalue,
            traffic_light=traffic_light,
        )

    def compute_multiple_horizons(
        self,
        horizons: list[int] = None,
        confidence_levels: list[float] = None,
        methods: list[VaRMethod] = None,
    ) -> pd.DataFrame:
        """Compute VaR for multiple horizons, confidence levels, and methods."""
        horizons = horizons or [1, 5, 10, 20]
        confidence_levels = confidence_levels or [0.95, 0.99]
        methods = methods or [VaRMethod.HISTORICAL, VaRMethod.PARAMETRIC_NORMAL]

        results = []
        for h in horizons:
            for cl in confidence_levels:
                for m in methods:
                    try:
                        res = self.compute_var(cl, h, m)
                        results.append({
                            "horizon": h,
                            "confidence": cl,
                            "method": m.value,
                            "var": res.var,
                            "cvar": res.cvar,
                            "var_amount": res.var_amount,
                            "cvar_amount": res.cvar_amount,
                        })
                    except Exception as e:
                        results.append({
                            "horizon": h,
                            "confidence": cl,
                            "method": m.value,
                            "error": str(e),
                        })

        return pd.DataFrame(results)
