"""IC (Information Coefficient) Analysis Module.

Comprehensive IC analysis for factor evaluation:
  - IC time series (daily/monthly)
  - IC mean, std, IR (Information Ratio)
  - IC distribution (skewness, kurtosis)
  - IC decay across horizons
  - Rank IC vs Pearson IC
  - Group IC (by sector, size, etc.)
  - Rolling IC windows
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class ICResult:
    """Result of IC analysis for a single factor."""
    factor_name: str
    ic_series: pd.Series              # Daily IC values
    rank_ic_series: pd.Series         # Daily Rank IC (Spearman)
    ic_mean: float                    # Mean IC
    ic_std: float                     # Std of IC
    ic_ir: float                      # Information Ratio = mean / std
    ic_skew: float                    # Skewness
    ic_kurt: float                    # Kurtosis
    ic_positive_pct: float            # % of positive IC days
    ic_autocorr: float                # IC autocorrelation (lag 1)
    rolling_ic: pd.DataFrame          # Rolling IC (multiple windows)
    monthly_ic: pd.Series             # Monthly average IC
    group_ic: dict[str, float]        # IC by group (sector/size)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, float]:
        return {
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "ic_ir": self.ic_ir,
            "ic_skew": self.ic_skew,
            "ic_kurt": self.ic_kurt,
            "ic_positive_pct": self.ic_positive_pct,
            "ic_autocorr": self.ic_autocorr,
        }


class ICAnalyzer:
    """Comprehensive IC Analysis for factor evaluation."""

    def __init__(
        self,
        forward_returns: pd.DataFrame,      # index=date, columns=symbol, values=forward returns
        factor_values: pd.DataFrame,        # index=date, columns=symbol, values=factor
        groups: pd.DataFrame | None = None,  # index=date, columns=symbol, values=group label
        ic_windows: list[int] = None,        # Rolling windows for IC
    ):
        """
        Args:
            forward_returns: Forward returns for each symbol at each date
            factor_values: Factor values for each symbol at each date
            groups: Optional group labels (sector, industry, size bucket)
            ic_windows: Rolling windows for IC calculation (default: [20, 60, 120])
        """
        self.forward_returns = forward_returns
        self.factor_values = factor_values
        self.groups = groups
        self.ic_windows = ic_windows or [20, 60, 120, 250]

        # Align data
        common_dates = forward_returns.index.intersection(factor_values.index)
        common_symbols = forward_returns.columns.intersection(factor_values.columns)

        self.forward_returns = forward_returns.loc[common_dates, common_symbols]
        self.factor_values = factor_values.loc[common_dates, common_symbols]

        if groups is not None:
            self.groups = groups.loc[common_dates, common_symbols]

    def analyze(self, factor_name: str) -> ICResult:
        """Run full IC analysis for a factor."""
        factor = self.factor_values
        returns = self.forward_returns

        # Daily Pearson IC
        ic_series = factor.corrwith(returns, axis=1)

        # Daily Rank IC (Spearman)
        rank_ic_series = factor.rank(axis=1).corrwith(returns.rank(axis=1), axis=1)

        # Basic statistics
        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
        ic_skew = stats.skew(ic_series.dropna())
        ic_kurt = stats.kurtosis(ic_series.dropna())
        ic_positive_pct = (ic_series > 0).mean()
        ic_autocorr = ic_series.autocorr(lag=1)

        # Rolling IC
        rolling_data = {}
        for window in self.ic_windows:
            rolling_ic = ic_series.rolling(window).mean()
            rolling_ir = ic_series.rolling(window).mean() / ic_series.rolling(window).std()
            rolling_data[f"ic_{window}"] = rolling_ic
            rolling_data[f"ir_{window}"] = rolling_ir
        rolling_ic_df = pd.DataFrame(rolling_data)

        # Monthly IC
        monthly_ic = ic_series.resample("ME").mean()

        # Group IC
        group_ic = {}
        if self.groups is not None:
            group_ic = self._compute_group_ic(factor, returns, self.groups)

        return ICResult(
            factor_name=factor_name,
            ic_series=ic_series,
            rank_ic_series=rank_ic_series,
            ic_mean=ic_mean,
            ic_std=ic_std,
            ic_ir=ic_ir,
            ic_skew=ic_skew,
            ic_kurt=ic_kurt,
            ic_positive_pct=ic_positive_pct,
            ic_autocorr=ic_autocorr,
            rolling_ic=rolling_ic_df,
            monthly_ic=monthly_ic,
            group_ic=group_ic,
            metadata={
                "n_obs": len(ic_series.dropna()),
                "date_range": (ic_series.index[0], ic_series.index[-1]),
            }
        )

    def _compute_group_ic(
        self,
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        groups: pd.DataFrame
    ) -> dict[str, float]:
        """Compute IC for each group."""
        group_ic = {}
        for date in factor.index:
            f = factor.loc[date].dropna()
            r = returns.loc[date].dropna()
            g = groups.loc[date].dropna()

            common = f.index.intersection(r.index).intersection(g.index)
            if len(common) < 10:
                continue

            f = f.loc[common]
            r = r.loc[common]
            g = g.loc[common]

            for grp in g.unique():
                mask = g == grp
                if mask.sum() >= 5:
                    ic = f[mask].corr(r[mask])
                    key = f"{date.strftime('%Y-%m')}_{grp}"
                    group_ic[key] = ic

        # Average by group
        avg_group_ic = {}
        for key, val in group_ic.items():
            grp = key.split("_")[-1]
            if grp not in avg_group_ic:
                avg_group_ic[grp] = []
            avg_group_ic[grp].append(val)

        return {grp: np.mean(vals) for grp, vals in avg_group_ic.items()}

    def analyze_multiple(self, factor_names: list[str]) -> dict[str, ICResult]:
        """Analyze multiple factors at once."""
        results = {}
        for name in factor_names:
            try:
                results[name] = self.analyze(name)
            except Exception as e:
                print(f"Failed to analyze {name}: {e}")
        return results

    def compare_factors(self, results: dict[str, ICResult]) -> pd.DataFrame:
        """Compare multiple factors side by side."""
        data = []
        for name, res in results.items():
            data.append({
                "factor": name,
                **res.summary()
            })
        return pd.DataFrame(data).set_index("factor").sort_values("ic_ir", ascending=False)

    def ic_decay_analysis(
        self,
        factor_name: str,
        max_horizon: int = 20
    ) -> pd.DataFrame:
        """Analyze IC decay across different forward horizons.

        Args:
            factor_name: Name of factor to analyze
            max_horizon: Maximum forward horizon (days)

        Returns:
            DataFrame with IC for each horizon
        """
        # This requires forward returns at different horizons
        # For now, return single horizon analysis
        del max_horizon
        res = self.analyze(factor_name)
        return pd.DataFrame({
            "horizon": [1],
            "ic_mean": [res.ic_mean],
            "ic_ir": [res.ic_ir],
            "ic_positive_pct": [res.ic_positive_pct],
        })
