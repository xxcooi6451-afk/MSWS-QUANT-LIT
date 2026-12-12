""""Alpha Decay Analysis Module."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize


@dataclass
class DecayResult:
    factor_name: str
    ic_by_horizon: dict[int, float]
    ir_by_horizon: dict[int, float]
    half_life: float | None
    decay_model: str
    decay_params: dict[str, float]
    optimal_horizon: int
    turnover_at_optimal: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "half_life": self.half_life,
            "decay_model": self.decay_model,
            "optimal_horizon": self.optimal_horizon,
            "turnover_at_optimal": self.turnover_at_optimal,
        }


class AlphaDecayAnalyzer:
    def __init__(
        self,
        factor_values: dict[int, pd.DataFrame],
        forward_returns: dict[int, pd.DataFrame],
        horizons: list[int] = None,
    ):
        self.factor_values = factor_values
        self.forward_returns = forward_returns
        self.horizons = horizons or [1, 5, 10, 20, 60, 120]

    def analyze(self, factor_name: str) -> DecayResult:
        ic_by_horizon = {}
        ir_by_horizon = {}

        for h in self.horizons:
            if h not in self.factor_values or h not in self.forward_returns:
                continue

            factor = self.factor_values[h]
            returns = self.forward_returns[h]

            common_dates = factor.index.intersection(returns.index)
            common_symbols = factor.columns.intersection(returns.columns)

            if len(common_dates) < 20 or len(common_symbols) < 10:
                continue

            f = factor.loc[common_dates, common_symbols]
            r = returns.loc[common_dates, common_symbols]

            daily_ic = f.corrwith(r, axis=1)
            ic_mean = daily_ic.mean()
            ic_std = daily_ic.std()

            ic_by_horizon[h] = ic_mean
            ir_by_horizon[h] = ic_mean / ic_std if ic_std > 0 else 0.0

        if not ic_by_horizon:
            raise ValueError(f"No valid horizons for factor {factor_name}")

        decay_model, decay_params, half_life = self._fit_decay_model(ic_by_horizon)

        optimal_horizon = max(ir_by_horizon, key=ir_by_horizon.get)

        turnover_at_optimal = 252 / optimal_horizon if optimal_horizon > 0 else 0

        return DecayResult(
            factor_name=factor_name,
            ic_by_horizon=ic_by_horizon,
            ir_by_horizon=ir_by_horizon,
            half_life=half_life,
            decay_model=decay_model,
            decay_params=decay_params,
            optimal_horizon=optimal_horizon,
            turnover_at_optimal=turnover_at_optimal,
            metadata={
                "n_horizons": len(ic_by_horizon),
                "horizons_analyzed": list(ic_by_horizon.keys()),
            }
        )

    def _fit_decay_model(
        self,
        ic_by_horizon: dict[int, float]
    ) -> tuple[str, dict[str, float], float | None]:
        horizons = np.array(sorted(ic_by_horizon.keys()))
        ics = np.array([ic_by_horizon[h] for h in horizons])

        valid = np.isfinite(ics) & (ics > 0)
        horizons = horizons[valid]
        ics = ics[valid]

        if len(horizons) < 3:
            return "insufficient_data", {}, None

        models = {}

        try:
            def exp_func(h, a, b):
                return a * np.exp(-b * h)

            popt, _ = optimize.curve_fit(exp_func, horizons, ics, p0=[ics[0], 0.01])
            pred = exp_func(horizons, *popt)
            r2 = 1 - np.sum((ics - pred) ** 2) / np.sum((ics - ics.mean()) ** 2)
            half_life = np.log(2) / popt[1] if popt[1] > 0 else None
            models["exponential"] = (r2, {"a": popt[0], "b": popt[1]}, half_life)
        except Exception:
            pass

        try:
            def power_func(h, a, b):
                return a * np.power(h, -b)

            popt, _ = optimize.curve_fit(power_func, horizons, ics, p0=[ics[0] * horizons[0], 0.5])
            pred = power_func(horizons, *popt)
            r2 = 1 - np.sum((ics - pred) ** 2) / np.sum((ics - ics.mean()) ** 2)
            half_life = (2 ** (1/popt[1]) - 1) * horizons[0] if popt[1] > 0 else None
            models["power_law"] = (r2, {"a": popt[0], "b": popt[1]}, half_life)
        except Exception:
            pass

        try:
            def linear_func(h, a, b):
                return a - b * h

            popt, _ = optimize.curve_fit(linear_func, horizons, ics)
            pred = linear_func(horizons, *popt)
            r2 = 1 - np.sum((ics - pred) ** 2) / np.sum((ics - ics.mean()) ** 2)
            half_life = popt[0] / (2 * popt[1]) if popt[1] > 0 else None
            models["linear"] = (r2, {"a": popt[0], "b": popt[1]}, half_life)
        except Exception:
            pass

        if not models:
            return "failed", {}, None

        best = max(models.items(), key=lambda x: x[1][0])
        return best[0], best[1][1], best[1][2]

    def analyze_multiple(self, factor_names: list[str]) -> dict[str, DecayResult]:
        results = {}
        for name in factor_names:
            try:
                results[name] = self.analyze(name)
            except Exception as e:
                print(f"Failed to analyze {name}: {e}")
        return results

    def compare_decay(self, results: dict[str, DecayResult]) -> pd.DataFrame:
        data = []
        for name, res in results.items():
            data.append({
                "factor": name,
                "half_life": res.half_life,
                "decay_model": res.decay_model,
                "optimal_horizon": res.optimal_horizon,
                "turnover_at_optimal": res.turnover_at_optimal,
                "ic_1d": res.ic_by_horizon.get(1, np.nan),
                "ic_20d": res.ic_by_horizon.get(20, np.nan),
            })
        return pd.DataFrame(data).set_index("factor")

    def estimate_rebalancing_cost(
        self,
        factor_name: str,
        cost_per_turnover: float = 0.001
    ) -> dict[int, float]:
        res = self.analyze(factor_name)

        net_alpha = {}
        for h in res.ic_by_horizon:
            gross_alpha = res.ic_by_horizon[h]
            turnover = 252 / h if h > 0 else 0
            cost = turnover * cost_per_turnover
            net_alpha[h] = gross_alpha - cost

        return net_alpha
