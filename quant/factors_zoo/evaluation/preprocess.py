"""Factor preprocessing: winsorize, standardize, and neutralize.

Reference: Qlib's data preprocessing pipeline.
These steps ensure factors are comparable and free from outliers,
scale differences, and industry/market-cap contamination.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize(
    factor_values: pd.Series,
    n_std: float = 3.0,
) -> pd.Series:
    """Clip extreme values beyond n_std standard deviations.

    Args:
        factor_values: Cross-sectional factor values.
        n_std: Number of standard deviations for clipping (default 3).

    Returns:
        Winsorized factor values (outliers replaced with boundary values).
    """
    mean = factor_values.mean()
    std = factor_values.std()
    if np.isnan(std) or std == 0:
        return factor_values

    lower = mean - n_std * std
    upper = mean + n_std * std
    return factor_values.clip(lower, upper)


def standardize(
    factor_values: pd.Series,
) -> pd.Series:
    """Z-score standardization: mean=0, std=1.

    Args:
        factor_values: Cross-sectional factor values.

    Returns:
        Standardized factor values.
    """
    mean = factor_values.mean()
    std = factor_values.std()
    if np.isnan(std) or std == 0:
        return factor_values - mean
    return (factor_values - mean) / std


def neutralize(
    factor_values: pd.Series,
    industry: pd.Series | None = None,
    market_cap: pd.Series | None = None,
) -> pd.Series:
    """Remove industry and market-cap effects from factor values.

    Uses OLS regression: factor ~ industry_dummies + log(market_cap).
    Returns the residual (pure alpha component).

    Args:
        factor_values: Cross-sectional factor values.
        industry: Industry labels per symbol (for one-hot encoding).
        market_cap: Market cap per symbol (log-transformed).

    Returns:
        Residual factor values after removing explained variance.
    """
    aligned = factor_values.copy()
    regressors: list[pd.Series] = []

    if industry is not None:
        dummies = pd.get_dummies(industry.reindex(aligned.index), drop_first=True)
        regressors.extend(dummies[col].astype(float) for col in dummies.columns)

    if market_cap is not None:
        cap = market_cap.reindex(aligned.index)
        log_cap = np.log(cap.clip(lower=1))
        regressors.append(log_cap)

    if not regressors:
        return factor_values

    X = pd.concat(regressors, axis=1)
    mask = X.notna().all(axis=1) & aligned.notna()
    if mask.sum() < len(regressors) + 2:
        return factor_values

    y = aligned[mask]
    X_valid = X[mask].values

    try:
        beta, _, _, _ = np.linalg.lstsq(X_valid, y.values, rcond=None)
        predicted = X_valid @ beta
        residual = y.values - predicted
        result = aligned.copy()
        result[mask] = residual
    except np.linalg.LinAlgError:
        return factor_values
    else:
        return result


def preprocess_factor(
    factor_values: pd.Series,
    industry: pd.Series | None = None,
    market_cap: pd.Series | None = None,
    method: str = "winsorize+standardize",
) -> pd.Series:
    """Full preprocessing pipeline for a factor.

    Args:
        factor_values: Cross-sectional factor values.
        industry: Industry labels (for neutralization).
        market_cap: Market cap (for neutralization).
        method: Pipeline steps, comma-separated.
            Options: winsorize, standardize, neutralize.
            Default: "winsorize+standardize".

    Returns:
        Preprocessed factor values.
    """
    result = factor_values.copy()
    steps = [s.strip().lower() for s in method.split("+")]

    for step in steps:
        if step == "winsorize":
            result = winsorize(result)
        elif step == "standardize":
            result = standardize(result)
        elif step == "neutralize":
            result = neutralize(result, industry=industry, market_cap=market_cap)
        elif step == "none" or step == "":
            pass
        else:
            raise ValueError(f"Unknown preprocessing step: {step}")

    return result
