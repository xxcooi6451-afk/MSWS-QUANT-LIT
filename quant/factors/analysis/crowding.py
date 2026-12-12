"""Factor Crowding Analysis Module."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class CrowdingResult:
    factor_name: str
    crowding_score: float
    correlation_with_market: float
    correlation_with_size: float
    correlation_with_value: float
    correlation_with_momentum: float
    holdings_concentration: float
    factor_momentum: float
    inflow_pressure: float
    risk_model_loadings: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_crowded(self, threshold: float = 0.7) -> bool:
        return self.crowding_score > threshold

    def warning_level(self) -> str:
        if self.crowding_score > 0.8:
            return "HIGH"
        if self.crowding_score > 0.6:
            return "MEDIUM"
        if self.crowding_score > 0.4:
            return "LOW"
        return "NONE"


class CrowdingAnalyzer:
    def __init__(
        self,
        factor_returns: pd.DataFrame,
        risk_model_factors: pd.DataFrame | None = None,
        fund_holdings: pd.DataFrame | None = None,
        lookback: int = 250,
    ):
        self.factor_returns = factor_returns
        self.risk_model_factors = risk_model_factors
        self.fund_holdings = fund_holdings
        self.lookback = lookback

    def analyze(self, factor_name: str) -> CrowdingResult:
        if factor_name not in self.factor_returns.columns:
            raise ValueError(f"Factor {factor_name} not found in factor_returns")

        factor_ret = self.factor_returns[factor_name].dropna()
        recent = factor_ret.tail(self.lookback)

        risk_corrs = {}
        if self.risk_model_factors is not None:
            common_dates = recent.index.intersection(self.risk_model_factors.index)
            if len(common_dates) > 30:
                f = recent.loc[common_dates]
                for rmf in self.risk_model_factors.columns:
                    rm = self.risk_model_factors.loc[common_dates, rmf]
                    risk_corrs[rmf] = f.corr(rm)

        factor_momentum = recent.tail(60).mean() * np.sqrt(252)
        cumulative = (1 + recent.tail(120)).prod() - 1
        inflow_pressure = max(0, cumulative)

        holdings_conc = 0.0
        if self.fund_holdings is not None:
            holdings_conc = self._compute_concentration(factor_name)

        factor_vol = recent.std() * np.sqrt(252)
        vol_score = 1 - min(factor_vol / 0.20, 1.0)

        crowding_components = {
            "risk_corr": max(abs(v) for v in risk_corrs.values()) if risk_corrs else 0,
            "momentum": min(abs(factor_momentum) / 0.20, 1.0),
            "inflow": min(inflow_pressure / 0.50, 1.0),
            "concentration": holdings_conc,
            "low_vol": vol_score,
        }

        weights = {"risk_corr": 0.3, "momentum": 0.25, "inflow": 0.2, "concentration": 0.15, "low_vol": 0.1}
        crowding_score = sum(crowding_components[k] * weights[k] for k in weights)

        return CrowdingResult(
            factor_name=factor_name,
            crowding_score=crowding_score,
            correlation_with_market=risk_corrs.get("market", 0),
            correlation_with_size=risk_corrs.get("size", 0),
            correlation_with_value=risk_corrs.get("value", 0),
            correlation_with_momentum=risk_corrs.get("momentum", 0),
            holdings_concentration=holdings_conc,
            factor_momentum=factor_momentum,
            inflow_pressure=inflow_pressure,
            risk_model_loadings=risk_corrs,
            metadata={
                "components": crowding_components,
                "weights": weights,
                "lookback": self.lookback,
            }
        )

    def _compute_concentration(self, factor_name: str) -> float:
        del factor_name
        return 0.0

    def analyze_all(self) -> dict[str, CrowdingResult]:
        results = {}
        for factor in self.factor_returns.columns:
            try:
                results[factor] = self.analyze(factor)
            except Exception as e:
                print(f"Failed to analyze {factor}: {e}")
        return results

    def get_crowded_factors(self, threshold: float = 0.7) -> list[str]:
        results = self.analyze_all()
        return [name for name, res in results.items() if res.is_crowded(threshold)]

    def decrowding_portfolio(
        self,
        long_factors: list[str],
        short_factors: list[str] | None = None,
        threshold: float = 0.7
    ) -> dict[str, float]:
        del short_factors, threshold
        results = self.analyze_all()

        weights = {}
        for factor in long_factors:
            if factor in results:
                res = results[factor]
                adj = 1 - res.crowding_score * 0.5
                weights[factor] = max(adj, 0.2)
            else:
                weights[factor] = 1.0

        total = sum(weights.values())
        if total > 0:
            weights = {k: v/total for k, v in weights.items()}

        return weights

    def early_warning_signals(self) -> dict[str, Any]:
        results = self.analyze_all()

        warnings: dict[str, Any] = {
            "high_crowding": [],
            "rising_crowding": [],
            "correlation_spike": [],
            "summary": {}
        }

        for name, res in results.items():
            if res.crowding_score > 0.8:
                warnings["high_crowding"].append({
                    "factor": name,
                    "score": res.crowding_score,
                    "level": res.warning_level()
                })

            if (
                "prev_score" in res.metadata
                and res.crowding_score - res.metadata["prev_score"] > 0.15
            ):
                warnings["rising_crowding"].append({
                    "factor": name,
                    "change": res.crowding_score - res.metadata["prev_score"]
                })

            for rmf, corr in res.risk_model_loadings.items():
                if abs(corr) > 0.8:
                    warnings["correlation_spike"].append({
                        "factor": name,
                        "risk_factor": rmf,
                        "correlation": corr
                    })

        warnings["summary"] = {
            "total_factors": len(results),
            "high_crowding_count": len(warnings["high_crowding"]),
            "rising_crowding_count": len(warnings["rising_crowding"]),
            "avg_crowding": np.mean([r.crowding_score for r in results.values()]),
        }

        return warnings
