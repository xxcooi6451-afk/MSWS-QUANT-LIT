"""Realized-volatility estimators and the volatility risk premium."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError


def realized_vol(close: pd.Series | np.ndarray, window: int = 20,
                 annualize: int = 252, method: str = "close") -> pd.Series:
    """Rolling realized volatility from close prices.

    Args:
        close: price series (index preserved when a Series is given).
        window: rolling window in bars.
        annualize: trading periods per year (252 for daily).
        method: ``"close"`` (std of log returns) or ``"parkinson"``
            (high-low range estimator, requires a DataFrame with high/low).
    """
    if window < 2:
        raise ConfigurationError("window must be >= 2")

    if method == "close":
        s = close if isinstance(close, pd.Series) else pd.Series(np.asarray(close, dtype=float))
        ret = np.log(s / s.shift(1))
        return ret.rolling(window, min_periods=window).std() * np.sqrt(annualize)

    if method == "parkinson":
        if not isinstance(close, pd.DataFrame) or not {"high", "low"} <= set(close.columns):
            raise ConfigurationError("parkinson realized_vol needs a DataFrame with 'high' and 'low'")
        hl = np.log(close["high"] / close["low"]) ** 2
        factor = 1.0 / (4.0 * np.log(2.0))
        return np.sqrt(factor * hl.rolling(window, min_periods=window).mean() * annualize)

    raise ConfigurationError(f"unknown method: {method!r}")


def vol_risk_premium(implied: pd.Series, realized: pd.Series,
                     window: int | None = None) -> pd.Series:
    """Volatility risk premium: ``implied - realized`` (positive => options rich).

    Optionally smoothed with a rolling mean when ``window`` is given.
    """
    if not isinstance(implied, pd.Series) or not isinstance(realized, pd.Series):
        raise ConfigurationError("implied and realized must be pandas Series")
    if window is not None:
        implied = implied.rolling(window, min_periods=window).mean()
        realized = realized.rolling(window, min_periods=window).mean()
    return implied - realized


def vol_premium_zscore(vrp: pd.Series, window: int = 60) -> pd.Series:
    """Rolling z-score of the volatility risk premium (for signal thresholds)."""
    mean = vrp.rolling(window, min_periods=window).mean()
    std = vrp.rolling(window, min_periods=window).std()
    return (vrp - mean) / std.replace(0, np.nan)


__all__ = ["realized_vol", "vol_risk_premium", "vol_premium_zscore"]
