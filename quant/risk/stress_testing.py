"""Stress Testing Framework.

Comprehensive stress testing for portfolio risk:
  - Historical scenario analysis (2008, 2015, 2020, etc.)
  - Hypothetical scenarios (rate shock, FX shock, liquidity crisis)
  - Factor-based stress testing (PCA, macro factors)
  - Reverse stress testing
  - Sensitivity analysis (Greeks, delta/gamma/vega)
  - Liquidity stress testing
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd


class ScenarioType(StrEnum):
    """Types of stress scenarios."""
    HISTORICAL = "historical"
    HYPOTHETICAL = "hypothetical"
    FACTOR = "factor"
    REVERSE = "reverse"
    LIQUIDITY = "liquidity"


@dataclass
class StressScenario:
    """Definition of a stress scenario."""
    name: str
    type: ScenarioType
    description: str
    shocks: dict[str, float]                    # factor -> shock magnitude (e.g., "equity" -> -0.30)
    correlations: dict[tuple[str, str], float] | None = None  # Correlation overrides
    probability: float | None = None            # Optional probability
    horizon: int = 1                            # Horizon in days


@dataclass
class StressResult:
    """Result of stress test for a scenario."""
    scenario_name: str
    portfolio_value: float
    stressed_value: float
    pnl: float
    pnl_pct: float
    var_breach: bool
    details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def loss_amount(self) -> float:
        return max(0, -self.pnl)

    @property
    def loss_pct(self) -> float:
        return max(0, -self.pnl_pct)


@dataclass
class SensitivityResult:
    """Sensitivity analysis result."""
    factor: str
    delta: float          # First-order sensitivity
    gamma: float          # Second-order sensitivity
    vega: float | None = None  # Volatility sensitivity
    theta: float | None = None  # Time decay


class StressTestEngine:
    """Comprehensive stress testing engine."""

    def __init__(
        self,
        portfolio_value: float,
        position_weights: dict[str, float],
        asset_returns: pd.DataFrame,
        factor_exposures: dict[str, dict[str, float]] | None = None,  # asset -> factor -> beta
        factor_returns: pd.DataFrame | None = None,
    ):
        """
        Args:
            portfolio_value: Total portfolio value
            position_weights: Asset -> weight
            asset_returns: Historical returns (date x asset)
            factor_exposures: Asset -> factor -> beta/exposure
            factor_returns: Factor returns history
        """
        self.portfolio_value = portfolio_value
        self.position_weights = position_weights
        self.asset_returns = asset_returns
        self.factor_exposures = factor_exposures or {}
        self.factor_returns = factor_returns

        # Pre-compute portfolio statistics
        self._compute_portfolio_stats()

    def _compute_portfolio_stats(self):
        """Pre-compute portfolio-level statistics."""
        weights = pd.Series(self.position_weights)
        weights = weights / weights.sum()  # Normalize

        if self.asset_returns is not None:
            common_assets = [a for a in weights.index if a in self.asset_returns.columns]
            if common_assets:
                w = weights[common_assets]
                rets = self.asset_returns[common_assets]
                self.portfolio_returns = (rets * w).sum(axis=1)
                self.portfolio_vol = self.portfolio_returns.std() * np.sqrt(252)
                self.cov_matrix = rets.cov() * 252
            else:
                self.portfolio_returns = pd.Series(dtype=float)
                self.portfolio_vol = 0.0
                self.cov_matrix = pd.DataFrame()
        else:
            self.portfolio_returns = pd.Series(dtype=float)
            self.portfolio_vol = 0.0
            self.cov_matrix = pd.DataFrame()

    def run_historical_scenarios(self) -> list[StressResult]:
        """Run standard historical stress scenarios."""
        scenarios = self._get_historical_scenarios()
        return self.run_scenarios(scenarios)

    def _get_historical_scenarios(self) -> list[StressScenario]:
        """Define standard historical scenarios."""
        return [
            StressScenario(
                name="GFC_2008",
                type=ScenarioType.HISTORICAL,
                description="Global Financial Crisis 2008-2009",
                shocks={
                    "equity": -0.50,
                    "credit_spread": 0.04,
                    "rates": -0.02,
                    "fx_usd": 0.15,
                    "commodity": -0.40,
                    "vol": 3.0,
                },
                probability=0.01,
            ),
            StressScenario(
                name="COVID_2020",
                type=ScenarioType.HISTORICAL,
                description="COVID-19 Market Crash March 2020",
                shocks={
                    "equity": -0.35,
                    "credit_spread": 0.02,
                    "rates": -0.01,
                    "fx_usd": 0.10,
                    "commodity": -0.30,
                    "vol": 4.0,
                },
                probability=0.02,
            ),
            StressScenario(
                name="EUR_CRISIS_2011",
                type=ScenarioType.HISTORICAL,
                description="European Debt Crisis 2011-2012",
                shocks={
                    "equity": -0.25,
                    "credit_spread": 0.03,
                    "rates": 0.01,
                    "fx_eur": -0.15,
                    "vol": 2.5,
                },
                probability=0.01,
            ),
            StressScenario(
                name="FLASH_CRASH_2010",
                type=ScenarioType.HISTORICAL,
                description="Flash Crash May 2010",
                shocks={
                    "equity": -0.10,
                    "vol": 5.0,
                },
                probability=0.005,
                horizon=1,
            ),
            StressScenario(
                name="ASIAN_CRISIS_1997",
                type=ScenarioType.HISTORICAL,
                description="Asian Financial Crisis 1997",
                shocks={
                    "equity": -0.55,
                    "fx_em": -0.40,
                    "rates": 0.05,
                    "vol": 3.0,
                },
                probability=0.005,
            ),
        ]

    def run_hypothetical_scenarios(self) -> list[StressResult]:
        """Run standard hypothetical stress scenarios."""
        scenarios = self._get_hypothetical_scenarios()
        return self.run_scenarios(scenarios)

    def _get_hypothetical_scenarios(self) -> list[StressScenario]:
        """Define standard hypothetical scenarios."""
        return [
            StressScenario(
                name="RATE_SHOCK_UP_200BP",
                type=ScenarioType.HYPOTHETICAL,
                description="Parallel rate shock +200bp",
                shocks={
                    "rates": 0.02,
                    "equity": -0.10,
                    "credit_spread": 0.005,
                },
            ),
            StressScenario(
                name="RATE_SHOCK_DOWN_200BP",
                type=ScenarioType.HYPOTHETICAL,
                description="Parallel rate shock -200bp",
                shocks={
                    "rates": -0.02,
                    "equity": 0.05,
                },
            ),
            StressScenario(
                name="EQUITY_CRASH_30",
                type=ScenarioType.HYPOTHETICAL,
                description="Equity market crash -30%",
                shocks={
                    "equity": -0.30,
                    "credit_spread": 0.01,
                    "vol": 2.0,
                },
            ),
            StressScenario(
                name="FX_USD_STRENGTH_20",
                type=ScenarioType.HYPOTHETICAL,
                description="USD strengthens 20%",
                shocks={
                    "fx_usd": 0.20,
                    "equity_em": -0.15,
                    "commodity": -0.10,
                },
            ),
            StressScenario(
                name="CREDIT_SPREAD_WIDENING",
                type=ScenarioType.HYPOTHETICAL,
                description="Credit spreads widen 200bp",
                shocks={
                    "credit_spread": 0.02,
                    "equity": -0.15,
                    "vol": 1.5,
                },
            ),
            StressScenario(
                name="COMMODITY_CRASH",
                type=ScenarioType.HYPOTHETICAL,
                description="Commodity prices crash -40%",
                shocks={
                    "commodity": -0.40,
                    "equity_energy": -0.25,
                    "fx_cad_aud": -0.15,
                },
            ),
            StressScenario(
                name="STAGFLATION",
                type=ScenarioType.HYPOTHETICAL,
                description="Stagflation: high inflation, low growth",
                shocks={
                    "rates": 0.03,
                    "equity": -0.20,
                    "commodity": 0.20,
                    "fx_usd": -0.10,
                },
            ),
        ]

    def run_factor_scenarios(self) -> list[StressResult]:
        """Run factor-based stress scenarios using PCA."""
        if self.factor_returns is None:
            return []

        scenarios = self._get_factor_scenarios()
        return self.run_scenarios(scenarios)

    def _get_factor_scenarios(self) -> list[StressScenario]:
        """Generate factor-based scenarios from PCA."""
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        # Fit PCA on factor returns
        scaler = StandardScaler()
        scaled = scaler.fit_transform(self.factor_returns.dropna())
        pca = PCA(n_components=min(5, len(self.factor_returns.columns)))
        pca.fit(scaled)

        scenarios = []
        factors = self.factor_returns.columns.tolist()

        # Scenario for each principal component
        for i in range(min(3, pca.n_components_)):
            comp = pca.components_[i]
            var_explained = pca.explained_variance_ratio_[i]

            # Positive and negative shocks
            for sign, name_suffix in [(1, "POS"), (-1, "NEG")]:
                shocks = {}
                for j, factor in enumerate(factors):
                    shocks[factor] = sign * comp[j] * 3  # 3 std shock

                scenarios.append(StressScenario(
                    name=f"PCA_PC{i+1}_{name_suffix}",
                    type=ScenarioType.FACTOR,
                    description=f"PCA PC{i+1} {name_suffix} shock (var={var_explained:.1%})",
                    shocks=shocks,
                    probability=0.001,
                ))

        return scenarios

    def run_reverse_stress_test(
        self,
        target_loss_pct: float = 0.20,
        max_iterations: int = 100,
    ) -> list[StressScenario]:
        """Reverse stress testing: find scenarios that cause target loss.

        Args:
            target_loss_pct: Target portfolio loss (e.g., 0.20 = 20%)
            max_iterations: Maximum optimization iterations

        Returns:
            List of scenarios that achieve target loss
        """
        # Use optimization to find worst-case scenarios
        from scipy.optimize import minimize

        # Define factor shocks as optimization variables
        n_factors = len(self.factor_returns.columns) if self.factor_returns is not None else 5

        def objective(shocks):
            # Minimize distance to target loss
            scenario = StressScenario(
                name="reverse",
                type=ScenarioType.REVERSE,
                description="Reverse stress test",
                shocks={f"factor_{i}": s for i, s in enumerate(shocks)},
            )
            results = self.run_scenarios([scenario])
            if results:
                loss = results[0].loss_pct
                return (loss - target_loss_pct) ** 2
            return 1e6

        # Multiple starting points for global optimization
        best_scenarios = []
        for _ in range(10):
            x0 = np.random.normal(0, 0.1, n_factors)
            bounds = [(-0.5, 0.5)] * n_factors  # Limit shock size
            result = minimize(objective, x0, bounds=bounds, method='L-BFGS-B')
            if result.fun < 1e-4:  # Close to target
                scenario = StressScenario(
                    name=f"reverse_{len(best_scenarios)+1}",
                    type=ScenarioType.REVERSE,
                    description=f"Reverse stress achieving {target_loss_pct:.0%} loss",
                    shocks={f"factor_{i}": float(s) for i, s in enumerate(result.x)},
                )
                best_scenarios.append(scenario)

        return best_scenarios

    def run_liquidity_stress(
        self,
        position_sizes: dict[str, float],
        avg_daily_volume: dict[str, float],
        participation_rates: list[float] = None,
    ) -> list[StressResult]:
        """Liquidity stress testing: cost of liquidation.

        Args:
            position_sizes: Asset -> position size (shares/units)
            avg_daily_volume: Asset -> average daily volume
            participation_rates: List of participation rates to test

        Returns:
            List of StressResult with liquidation costs
        """
        participation_rates = participation_rates or [0.05, 0.10, 0.20, 0.30]
        results = []

        for rate in participation_rates:
            total_cost = 0.0
            details = {}

            for asset, size in position_sizes.items():
                volume = avg_daily_volume.get(asset, 0)
                if volume <= 0:
                    continue

                # Days to liquidate
                days = size / (volume * rate)

                # Market impact (Almgren-Chriss model simplified)
                # Impact = spread/2 + temp_impact + perm_impact
                spread_cost = 0.0005  # 5 bps spread
                temp_impact = 0.1 * np.sqrt(size / (volume * rate))  # Temporary impact
                perm_impact = 0.05 * (size / volume)  # Permanent impact

                cost_pct = spread_cost + temp_impact + perm_impact
                cost = abs(position_sizes.get(asset, 0)) * cost_pct
                total_cost += cost
                details[asset] = {
                    "days_to_liquidate": days,
                    "cost_pct": cost_pct,
                    "cost": cost,
                }

            stressed_value = self.portfolio_value - total_cost
            results.append(StressResult(
                scenario_name=f"LIQUIDITY_PART_{int(rate*100)}PCT",
                portfolio_value=self.portfolio_value,
                stressed_value=stressed_value,
                pnl=-total_cost,
                pnl_pct=-total_cost / self.portfolio_value,
                var_breach=total_cost / self.portfolio_value > 0.05,
                details=details,
                metadata={"participation_rate": rate},
            ))

        return results

    def run_scenarios(self, scenarios: list[StressScenario]) -> list[StressResult]:
        """Run a list of stress scenarios.

        Args:
            scenarios: List of StressScenario objects

        Returns:
            List of StressResult objects
        """
        results = []

        for scenario in scenarios:
            result = self._apply_scenario(scenario)
            results.append(result)

        return results

    def _apply_scenario(self, scenario: StressScenario) -> StressResult:
        """Apply a single scenario to the portfolio."""
        # Start with portfolio value
        stressed_value = self.portfolio_value
        pnl = 0.0
        details = {}

        # Apply factor shocks if we have factor exposures
        if self.factor_exposures and self.asset_returns is not None:
            # Compute portfolio factor betas
            portfolio_betas = {}
            for asset, weight in self.position_weights.items():
                if asset in self.factor_exposures:
                    for factor, beta in self.factor_exposures[asset].items():
                        if factor not in portfolio_betas:
                            portfolio_betas[factor] = 0.0
                        portfolio_betas[factor] += weight * beta

            # Apply shocks
            for factor, beta in portfolio_betas.items():
                if factor in scenario.shocks:
                    shock = scenario.shocks[factor]
                    factor_pnl = beta * shock
                    pnl += factor_pnl
                    details[f"factor_{factor}"] = {
                        "beta": beta,
                        "shock": shock,
                        "contribution": factor_pnl,
                    }

        # If no factor model, apply simple asset-level shocks
        if not details and self.asset_returns is not None:
            for asset, weight in self.position_weights.items():
                # Map asset to scenario shock
                asset_shock = self._map_asset_to_shock(asset, scenario.shocks)
                if asset_shock != 0:
                    pnl += weight * asset_shock
                    details[asset] = {
                        "weight": weight,
                        "shock": asset_shock,
                        "contribution": weight * asset_shock,
                    }

        # Add correlation effects if specified
        if scenario.correlations and self.cov_matrix is not None:
            corr_adjustment = self._compute_correlation_adjustment(scenario)
            pnl += corr_adjustment
            details["correlation_adjustment"] = corr_adjustment

        stressed_value = self.portfolio_value * (1 + pnl)

        return StressResult(
            scenario_name=scenario.name,
            portfolio_value=self.portfolio_value,
            stressed_value=stressed_value,
            pnl=self.portfolio_value * pnl,
            pnl_pct=pnl,
            var_breach=pnl < -0.05,  # 5% loss threshold
            details=details,
            metadata={
                "scenario_type": scenario.type.value,
                "description": scenario.description,
                "horizon": scenario.horizon,
            }
        )

    def _map_asset_to_shock(self, asset: str, shocks: dict[str, float]) -> float:
        """Map asset to appropriate shock based on asset class."""
        # Simple mapping - in production, use asset classification
        asset_lower = asset.lower()

        if "equity" in shocks and any(x in asset_lower for x in ["stock", "etf", "index"]):
            return shocks["equity"]
        if "credit_spread" in shocks and "bond" in asset_lower:
            return -shocks["credit_spread"] * 5  # Duration ~5
        if "rates" in shocks and "bond" in asset_lower:
            return -shocks["rates"] * 5
        if "fx_usd" in shocks and any(x in asset_lower for x in ["usd", "dollar"]):
            return shocks["fx_usd"]
        if "commodity" in shocks and any(x in asset_lower for x in ["commod", "oil", "gold"]):
            return shocks["commodity"]
        if "vol" in shocks and "option" in asset_lower:
            return -shocks["vol"] * 0.1

        return 0.0

    def _compute_correlation_adjustment(self, scenario: StressScenario) -> float:
        """Compute PnL adjustment from correlation changes."""
        # Simplified: assume portfolio vol increases with correlation
        if not scenario.correlations:
            return 0.0

        # Portfolio variance with stressed correlations
        weights = pd.Series(self.position_weights)
        common = [a for a in weights.index if a in self.cov_matrix.columns and a in self.cov_matrix.index]
        if len(common) < 2:
            return 0.0

        w = weights[common].values
        base_cov = self.cov_matrix.loc[common, common].values

        # Apply correlation overrides
        stressed_cov = base_cov.copy()
        for (a1, a2), corr in scenario.correlations.items():
            if a1 in common and a2 in common:
                i = common.index(a1)
                j = common.index(a2)
                stressed_cov[i, j] = corr * np.sqrt(base_cov[i, i] * base_cov[j, j])
                stressed_cov[j, i] = stressed_cov[i, j]

        base_var = w @ base_cov @ w
        stressed_var = w @ stressed_cov @ w

        # Return PnL from variance increase (simplified)
        return -0.5 * (stressed_var - base_var)

    def sensitivity_analysis(
        self,
        asset: str,
        factor_shocks: dict[str, float] = None,
    ) -> SensitivityResult:
        """Compute sensitivities (delta, gamma) for an asset."""
        if asset not in self.position_weights:
            return SensitivityResult(factor=asset, delta=0.0, gamma=0.0)

        weight = self.position_weights[asset]

        if self.factor_exposures and asset in self.factor_exposures:
            # Delta = sum of factor betas * factor shocks
            delta = 0.0
            gamma = 0.0

            if factor_shocks:
                for factor, shock in factor_shocks.items():
                    beta = self.factor_exposures[asset].get(factor, 0)
                    delta += beta * shock
                    # Gamma approx: second-order effect
                    gamma += beta * shock * 0.5  # Simplified

            return SensitivityResult(factor=asset, delta=delta, gamma=gamma)

        return SensitivityResult(factor=asset, delta=weight, gamma=0.0)

    def generate_report(self, results: list[StressResult]) -> pd.DataFrame:
        """Generate stress test report as DataFrame."""
        data = []
        for r in results:
            data.append({
                "Scenario": r.scenario_name,
                "Portfolio Value": r.portfolio_value,
                "Stressed Value": r.stressed_value,
                "PnL": r.pnl,
                "PnL %": f"{r.pnl_pct:.2%}",
                "Loss %": f"{r.loss_pct:.2%}",
                "VaR Breach": "YES" if r.var_breach else "NO",
                "Type": r.metadata.get("scenario_type", ""),
            })
        return pd.DataFrame(data)

    def get_worst_scenarios(self, results: list[StressResult], top_n: int = 5) -> list[StressResult]:
        """Get worst-case scenarios by loss."""
        sorted_results = sorted(results, key=lambda x: x.loss_pct, reverse=True)
        return sorted_results[:top_n]
