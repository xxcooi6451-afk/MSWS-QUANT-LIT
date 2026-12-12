"""Turnover Analysis Module.

Analyzes portfolio turnover from factor-based selection:
  - Factor turnover (how much factor values change)
  - Portfolio turnover from rebalancing
  - Turnover cost estimation
  - Optimal rebalancing schedule
  - Transaction cost modeling
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TurnoverResult:
    """Result of turnover analysis."""
    factor_name: str
    factor_turnover: float              # Factor value turnover (daily)
    portfolio_turnover: float           # Portfolio turnover (annualized)
    rebalancing_frequency: int          # Days between rebalancing
    transaction_cost: float             # Estimated cost per rebalance
    total_annual_cost: float            # Total annual transaction cost
    net_alpha_after_cost: float         # Alpha net of costs
    optimal_frequency: int              # Optimal rebalancing days
    metadata: dict[str, Any] = field(default_factory=dict)


class TurnoverAnalyzer:
    """Analyzes turnover and transaction costs for factor portfolios."""

    def __init__(
        self,
        factor_values: pd.DataFrame,        # index=date, columns=symbol
        forward_returns: pd.DataFrame,      # index=date, columns=symbol
        cost_bps: float = 10.0,             # Cost in basis points per trade
        slippage_bps: float = 5.0,          # Slippage in basis points
    ):
        self.factor_values = factor_values
        self.forward_returns = forward_returns
        self.cost_bps = cost_bps
        self.slippage_bps = slippage_bps
        self.total_cost_bps = cost_bps + slippage_bps

    def analyze(self, factor_name: str, top_n: int = 20) -> TurnoverResult:
        """Analyze turnover for a factor-based portfolio."""
        # Align data
        common_dates = self.factor_values.index.intersection(self.forward_returns.index)
        common_symbols = self.factor_values.columns.intersection(self.forward_returns.columns)

        factor = self.factor_values.loc[common_dates, common_symbols]
        returns = self.forward_returns.loc[common_dates, common_symbols]

        # Factor turnover: how much do factor ranks change day to day
        factor_ranks = factor.rank(axis=1, ascending=False)
        rank_changes = factor_ranks.diff().abs()
        daily_factor_turnover = rank_changes.sum(axis=1).mean() / len(common_symbols)

        # Portfolio turnover for different rebalancing frequencies
        frequencies = [1, 5, 10, 20, 60]  # days
        best_result: dict[str, Any] | None = None
        best_net_alpha = -np.inf

        for freq in frequencies:
            if freq > len(factor):
                continue

            # Simulate portfolio at this frequency
            net_alpha, turnover, cost = self._simulate_portfolio(
                factor, returns, freq, top_n
            )

            if net_alpha > best_net_alpha:
                best_net_alpha = net_alpha
                best_result = {
                    "frequency": int(freq),
                    "turnover": turnover,
                    "cost": cost,
                    "net_alpha": net_alpha,
                }

        if best_result is None:
            raise ValueError("Could not simulate portfolio")

        # Factor turnover is reported as the daily rank-change mean above.

        return TurnoverResult(
            factor_name=factor_name,
            factor_turnover=daily_factor_turnover,
            portfolio_turnover=best_result["turnover"],
            rebalancing_frequency=best_result["frequency"],
            transaction_cost=best_result["cost"],
            total_annual_cost=best_result["cost"] * (252 / best_result["frequency"]),
            net_alpha_after_cost=best_result["net_alpha"],
            optimal_frequency=best_result["frequency"],
            metadata={
                "cost_bps": self.cost_bps,
                "slippage_bps": self.slippage_bps,
                "top_n": top_n,
            }
        )

    def _simulate_portfolio(
        self,
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        frequency: int,
        top_n: int
    ) -> tuple[float, float, float]:
        """Simulate portfolio at given rebalancing frequency."""
        n_days = len(factor)
        n_rebalances = n_days // frequency

        total_return = 0.0
        total_turnover = 0.0
        previous_top: set[str] = set()

        for i in range(n_rebalances):
            date_idx = i * frequency
            if date_idx >= n_days:
                break

            # Get factor values at rebalance date
            f = factor.iloc[date_idx].dropna()

            # Select top N
            top_symbols = f.nlargest(top_n).index

            # Get returns for holding period
            end_idx = min(date_idx + frequency, n_days - 1)
            period_returns = returns.iloc[date_idx + 1:end_idx + 1][top_symbols]

            if len(period_returns) > 0:
                portfolio_return = period_returns.mean().mean()
                total_return += portfolio_return

            # Calculate turnover (simplified: full turnover at each rebalance)
            curr_top: set[str] = set(top_symbols)
            if i > 0:
                overlap = len(curr_top & previous_top)
                turnover = 1 - overlap / top_n
                total_turnover += turnover
            previous_top = curr_top


        avg_return = total_return / max(n_rebalances, 1)
        avg_turnover = total_turnover / max(n_rebalances - 1, 1)
        annual_turnover = avg_turnover * (252 / frequency)
        cost = annual_turnover * (self.total_cost_bps / 10000)
        net_alpha = avg_return * (252 / frequency) - cost

        return net_alpha, annual_turnover, cost

    def analyze_multiple(self, factor_names: list[str], top_n: int = 20) -> dict[str, TurnoverResult]:
        results = {}
        for name in factor_names:
            try:
                results[name] = self.analyze(name, top_n)
            except Exception as e:
                print(f"Failed to analyze {name}: {e}")
        return results

    def compare_turnover(self, results: dict[str, TurnoverResult]) -> pd.DataFrame:
        data = []
        for name, res in results.items():
            data.append({
                "factor": name,
                "factor_turnover_daily": res.factor_turnover,
                "portfolio_turnover_annual": res.portfolio_turnover,
                "optimal_frequency": res.rebalancing_frequency,
                "annual_cost_bps": res.total_annual_cost * 10000,
                "net_alpha_after_cost": res.net_alpha_after_cost,
            })
        return pd.DataFrame(data).set_index("factor")

    def optimal_rebalancing_schedule(
        self,
        factor_name: str,
        max_frequency: int = 60
    ) -> pd.DataFrame:
        """Find optimal rebalancing frequency for a factor."""
        del factor_name
        common_dates = self.factor_values.index.intersection(self.forward_returns.index)
        common_symbols = self.factor_values.columns.intersection(self.forward_returns.columns)

        factor = self.factor_values.loc[common_dates, common_symbols]
        returns = self.forward_returns.loc[common_dates, common_symbols]

        results = []
        for freq in range(1, min(max_frequency, len(factor)) + 1):
            try:
                net_alpha, turnover, cost = self._simulate_portfolio(factor, returns, freq, 20)
                results.append({
                    "frequency": freq,
                    "net_alpha": net_alpha,
                    "turnover": turnover,
                    "cost": cost,
                })
            except Exception:
                pass

        return pd.DataFrame(results)
