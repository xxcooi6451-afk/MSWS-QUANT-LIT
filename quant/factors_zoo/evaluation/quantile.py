"""Quantile return analysis for factors (reference: alphalens)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def factor_quantile_returns(
    factor_values: pd.DataFrame | pd.Series,
    forward_returns: pd.DataFrame | pd.Series,
    quantiles: int = 5,
) -> pd.DataFrame:
    """Compute average forward returns by factor quantile.

    A good factor should show monotonic returns across quantiles:
    Q1 (lowest factor) -> lowest return, Qn (highest factor) -> highest return.

    Args:
        factor_values: Cross-sectional factor values (Series or DataFrame).
        forward_returns: Forward returns (Series or DataFrame).
        quantiles: Number of quantile groups (default 5).

    Returns:
        DataFrame with columns: mean_return, std_return, count, sharpe, net_return.
        Index is quantile number (0 to quantiles-1).
        Returns empty DataFrame if insufficient data.
    """
    # Handle both Series and DataFrame inputs
    if isinstance(factor_values, pd.DataFrame) and isinstance(forward_returns, pd.DataFrame):
        # Panel data: compute quantile returns for each date, then average
        common_dates = factor_values.index.intersection(forward_returns.index)
        common_symbols = factor_values.columns.intersection(forward_returns.columns)
        if len(common_dates) == 0 or len(common_symbols) == 0:
            return pd.DataFrame(columns=["mean_return", "std_return", "count", "sharpe", "net_return"])

        daily_results = []
        for date in common_dates:
            fv = factor_values.loc[date, common_symbols]
            fr = forward_returns.loc[date, common_symbols]
            aligned = pd.concat([fv, fr], axis=1, join="inner")
            aligned.columns = ["factor", "return"]
            aligned = aligned.dropna()

            if len(aligned) < quantiles:
                continue

            aligned["quantile"] = pd.qcut(
                aligned["factor"], q=quantiles, labels=False, duplicates="drop"
            )
            daily = aligned.groupby("quantile")["return"].agg(["mean", "std", "count"])
            daily_results.append(daily)

        if not daily_results:
            return pd.DataFrame(columns=["mean_return", "std_return", "count", "sharpe", "net_return"])

        # Average across dates
        combined = pd.concat(daily_results)
        result = combined.groupby(level=0).mean()
        result.columns = ["mean_return", "std_return", "count"]

        result["sharpe"] = result["mean_return"] / result["std_return"] * np.sqrt(252)
        result["sharpe"] = result["sharpe"].fillna(0)
        result["net_return"] = result["mean_return"]
        result.index = result.index.astype(int)
        return result[["mean_return", "std_return", "count", "sharpe", "net_return"]]

    # Series input (single cross-section)
    aligned = pd.concat([factor_values, forward_returns], axis=1, join="inner")
    aligned.columns = ["factor", "return"]
    aligned = aligned.dropna()

    if len(aligned) < quantiles:
        return pd.DataFrame(columns=["mean_return", "std_return", "count", "sharpe", "net_return"])

    aligned["quantile"] = pd.qcut(
        aligned["factor"], q=quantiles, labels=False, duplicates="drop"
    )

    result = aligned.groupby("quantile")["return"].agg(["mean", "std", "count"])
    result.columns = ["mean_return", "std_return", "count"]
    result["sharpe"] = result["mean_return"] / result["std_return"] * np.sqrt(252)
    result["sharpe"] = result["sharpe"].fillna(0)
    result["net_return"] = result["mean_return"]
    result.index = result.index.astype(int)
    return result[["mean_return", "std_return", "count", "sharpe", "net_return"]]


def is_monotonic(quantile_returns: pd.DataFrame | dict) -> bool:
    """Check if quantile returns are monotonically increasing."""
    if isinstance(quantile_returns, dict):
        returns = [quantile_returns[q].get("mean_return", 0) for q in sorted(quantile_returns.keys())]
    else:
        returns = quantile_returns["mean_return"].values
    if len(returns) < 2:
        return False
    return bool(np.all(np.diff(returns) >= 0) or np.all(np.diff(returns) <= 0))
