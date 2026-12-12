"""Numerically stable OLS regression helpers and public engine API."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from quant.backtest.regression_fit import fit_ols
from quant.exceptions import ConfigurationError, DataError

if TYPE_CHECKING:
    from quant.backtest.multi_factor_model import RegressionResult


def _student_t_cdf(t: float, df: int) -> float:
    """Approximate the Student-t CDF without SciPy."""
    if df <= 0:
        raise ConfigurationError(f"自由度必须 > 0，得到 {df}")
    x = df / (df + t * t)
    incomplete_beta = _incomplete_beta(x, df / 2.0, 0.5)
    if t >= 0:
        return 1.0 - 0.5 * incomplete_beta
    return 0.5 * incomplete_beta


def _incomplete_beta(
    x: float,
    a: float,
    b: float,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> float:
    """Regularized incomplete beta function using a continued fraction."""
    if x < 0 or x > 1:
        raise DataError(f"x 必须在 [0, 1] 之间: {x}")
    if x == 0:
        return 0.0
    if x == 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _incomplete_beta(1 - x, b, a, max_iter, tol)

    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1 - x)
    )
    return front * _betacf(x, a, b, max_iter, tol) / a


def _betacf(
    x: float,
    a: float,
    b: float,
    max_iter: int,
    tol: float,
) -> float:
    """Lentz continued-fraction expansion for the incomplete beta function."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d

    for iteration in range(1, max_iter + 1):
        doubled = 2 * iteration
        aa = iteration * (b - iteration) * x / ((qam + doubled) * (a + doubled))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c

        aa = -(a + iteration) * (qab + iteration) * x / ((a + doubled) * (qap + doubled))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < tol:
            break
    return h


def _two_tailed_p_value(t: float, df: int) -> float:
    """Two-tailed p-value for a Student-t statistic."""
    return 2.0 * (1.0 - _student_t_cdf(abs(t), df))


class OLSRegression:
    """OLS regression engine using a numerically stable QR decomposition."""

    @staticmethod
    def fit(
        y: np.ndarray,
        X: np.ndarray,
        factor_names: Sequence[str],
        *,
        add_intercept: bool = True,
    ) -> RegressionResult:
        """Fit ``y = X beta + alpha + epsilon`` and return full statistics."""
        return fit_ols(y, X, factor_names, add_intercept=add_intercept)

    @staticmethod
    def rolling_fit(
        y: np.ndarray,
        X: np.ndarray,
        factor_names: Sequence[str],
        window: int,
        *,
        min_obs: int | None = None,
        add_intercept: bool = True,
    ) -> list[RegressionResult | None]:
        """Fit a rolling-window OLS model for time-varying factor betas."""
        effective_min_obs = window if min_obs is None else min_obs
        y_array = np.asarray(y, dtype=np.float64)
        X_array = np.asarray(X, dtype=np.float64)
        results: list[RegressionResult | None] = []

        for index in range(y_array.shape[0]):
            if index < effective_min_obs - 1:
                results.append(None)
                continue
            start = max(0, index - window + 1)
            try:
                results.append(
                    OLSRegression.fit(
                        y_array[start:index + 1],
                        X_array[start:index + 1],
                        factor_names,
                        add_intercept=add_intercept,
                    )
                )
            except ValueError:
                results.append(None)
        return results
