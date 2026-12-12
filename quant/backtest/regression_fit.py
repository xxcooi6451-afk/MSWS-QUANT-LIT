"""Numerically stable helpers used by :class:`OLSRegression`."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from quant.backtest.multi_factor_model import RegressionResult
from quant.exceptions import DataError


def _validate_inputs(
    y: np.ndarray,
    X: np.ndarray,
    factor_names: Sequence[str],
    add_intercept: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    y_array = np.asarray(y, dtype=np.float64).ravel()
    X_array = np.asarray(X, dtype=np.float64)

    if y_array.shape[0] != X_array.shape[0]:
        raise DataError(
            f"y ({y_array.shape[0]}) 与 X ({X_array.shape[0]}) 观测数不一致"
        )
    if X_array.shape[1] != len(factor_names):
        raise DataError(
            f"X 列数 ({X_array.shape[1]}) 与 factor_names ({len(factor_names)}) 不一致"
        )
    if np.any(np.isnan(y_array)) or np.any(np.isnan(X_array)):
        raise DataError("输入含 NaN")
    if np.any(np.isinf(y_array)) or np.any(np.isinf(X_array)):
        raise DataError("输入含 Inf")

    n_obs = y_array.shape[0]
    n_params = X_array.shape[1] + (1 if add_intercept else 0)
    if n_obs < n_params + 2:
        raise DataError(f"观测数 {n_obs} 不足以估计 ({n_params} 个参数)")
    return y_array, X_array, n_obs


def _build_design_matrix(
    X: np.ndarray,
    n_obs: int,
    factor_names: Sequence[str],
    add_intercept: bool,
) -> tuple[np.ndarray, list[str]]:
    if not add_intercept:
        return X, list(factor_names)
    return np.column_stack([np.ones(n_obs), X]), ["alpha"] + list(factor_names)


def _solve_qr(
    X_full: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        Q, R = np.linalg.qr(X_full, mode="reduced")
    except np.linalg.LinAlgError as exc:
        raise DataError(f"QR 分解失败：{exc}") from exc

    try:
        beta = np.linalg.solve(R, Q.T @ y)
    except np.linalg.LinAlgError as exc:
        raise DataError(f"R 矩阵奇异（多重共线性）：{exc}") from exc
    return Q, R, beta


def _fit_statistics(
    X_full: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float, int, float]:
    residuals = y - X_full @ beta
    n_obs, n_params = X_full.shape
    degrees_of_freedom = n_obs - n_params
    if degrees_of_freedom <= 0:
        raise DataError(f"自由度 <= 0：n={n_obs}, params={n_params}")

    residual_sum_squares = float(residuals @ residuals)
    total_sum_squares = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 if total_sum_squares == 0 else 1.0 - residual_sum_squares / total_sum_squares
    adjusted_r_squared = 1.0 - (1.0 - r_squared) * (n_obs - 1) / degrees_of_freedom
    residual_variance = residual_sum_squares / degrees_of_freedom
    return (
        residuals,
        residual_sum_squares,
        total_sum_squares,
        r_squared,
        adjusted_r_squared,
        degrees_of_freedom,
        residual_variance,
    )


def _coefficient_statistics(
    R: np.ndarray,
    beta: np.ndarray,
    residual_variance: float,
    degrees_of_freedom: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_params = R.shape[1]
    from quant.backtest.regression import _two_tailed_p_value
    try:
        R_inverse = np.linalg.inv(R)
        covariance = residual_variance * (R_inverse @ R_inverse.T)
        standard_errors = np.sqrt(np.diag(covariance))
    except (np.linalg.LinAlgError, ValueError):
        standard_errors = np.full(n_params, np.nan)

    t_statistics = np.where(standard_errors > 1e-12, beta / standard_errors, 0.0)
    p_values = np.array(
        [_two_tailed_p_value(float(value), degrees_of_freedom) for value in t_statistics]
    )
    return standard_errors, t_statistics, p_values


def _build_regression_result(
    beta: np.ndarray,
    residuals: np.ndarray,
    standard_errors: np.ndarray,
    t_statistics: np.ndarray,
    p_values: np.ndarray,
    factor_names: Sequence[str],
    r_squared: float,
    adjusted_r_squared: float,
    n_obs: int,
    add_intercept: bool,
) -> RegressionResult:
    if add_intercept:
        alpha = float(beta[0])
        alpha_t = float(t_statistics[0])
        beta_values = tuple(float(value) for value in beta[1:])
        std_errors = tuple(float(value) for value in standard_errors[1:])
        t_values = tuple(float(value) for value in t_statistics[1:])
        p_value_values = tuple(float(value) for value in p_values[1:])
    else:
        alpha = 0.0
        alpha_t = 0.0
        beta_values = tuple(float(value) for value in beta)
        std_errors = tuple(float(value) for value in standard_errors)
        t_values = tuple(float(value) for value in t_statistics)
        p_value_values = tuple(float(value) for value in p_values)

    return RegressionResult(
        betas=beta_values,
        factor_names=tuple(factor_names),
        alpha=alpha,
        alpha_t=alpha_t,
        r_squared=float(r_squared),
        adj_r_squared=float(adjusted_r_squared),
        residuals=tuple(float(value) for value in residuals),
        n_obs=n_obs,
        n_factors=len(factor_names),
        std_errors=std_errors,
        t_stats=t_values,
        p_values=p_value_values,
    )


def fit_ols(
    y: np.ndarray,
    X: np.ndarray,
    factor_names: Sequence[str],
    *,
    add_intercept: bool = True,
) -> RegressionResult:
    """Fit an OLS model while preserving the historical validation semantics."""
    y_array, X_array, n_obs = _validate_inputs(y, X, factor_names, add_intercept)
    X_full, _ = _build_design_matrix(X_array, n_obs, factor_names, add_intercept)
    _, R, beta = _solve_qr(X_full, y_array)
    (
        residuals,
        _,
        _,
        r_squared,
        adjusted_r_squared,
        degrees_of_freedom,
        residual_variance,
    ) = _fit_statistics(X_full, y_array, beta)
    standard_errors, t_statistics, p_values = _coefficient_statistics(
        R, beta, residual_variance, degrees_of_freedom
    )
    return _build_regression_result(
        beta,
        residuals,
        standard_errors,
        t_statistics,
        p_values,
        factor_names,
        r_squared,
        adjusted_r_squared,
        n_obs,
        add_intercept,
    )


__all__ = ["fit_ols"]
