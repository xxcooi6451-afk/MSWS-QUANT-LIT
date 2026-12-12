from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import linalg

if TYPE_CHECKING:
    import pandas as pd


def _kernel_weight(lag: int, bandwidth: int, kernel: str) -> float:
    """HAC 核权重。bandwidth 为最大滞后阶数 L，权重在 lag=L 处仍为正。"""
    if kernel == "bartlett":
        return 1.0 - lag / (bandwidth + 1)
    if kernel == "uniform":
        return 1.0
    if kernel == "parzen":
        z = lag / (bandwidth + 1)
        if z <= 0.5:
            return 1 - 6 * z ** 2 + 6 * z ** 3
        return 2 * (1 - z) ** 3
    raise ValueError(
        f"Unknown kernel: {kernel}. Choose from: bartlett, uniform, parzen"
    )


@dataclass(frozen=True)
class PurgedCVResult:
    """Result of purged cross-validation."""
    train_indices: list
    test_indices: list
    embargo_pct: float
    n_splits: int
    n_samples: int
def purged_kfold_cv(
    n_samples: int,
    n_splits: int = 5,
    embargo_pct: float = 0.02,
    shuffle: bool = False,
    random_state: int | None = None,
) -> list:
    """Purged K-Fold Cross-Validation for time series data."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if not 0 <= embargo_pct < 1:
        raise ValueError("embargo_pct must be in [0, 1)")

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        indices = rng.permutation(indices)

    fold_size = n_samples // n_splits
    remainder = n_samples % n_splits

    results = []
    start = 0

    for i in range(n_splits):
        test_size = fold_size + (1 if i < remainder else 0)
        test_start = start
        test_end = start + test_size

        test_idx = indices[test_start:test_end]

        embargo_size = int(len(test_idx) * embargo_pct)
        embargo_end = min(n_samples, test_end + embargo_size)
        embargo_start = max(0, test_start - embargo_size)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[embargo_start:embargo_end] = False

        train_idx = indices[train_mask]

        results.append((train_idx, test_idx))
        start = test_end

    return results
@dataclass(frozen=True)
class ClusteredSE:
    """Clustered standard error results."""
    se: np.ndarray
    n_clusters: int
    cluster_variable: str


def clustered_standard_errors(
    X: np.ndarray,
    residuals: np.ndarray,
    clusters: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute clustered standard errors (Liang-Zeger, 1986).

    V_cluster = (X'X)^-1 (sum_g X_g' e_g e_g' X_g) (X'X)^-1

    Args:
        X: Design matrix (n_samples, n_features).
        residuals: Residuals (n_samples,).
        clusters: Cluster assignments (n_samples,).

    Returns:
        Clustered standard errors (n_features,).
    """
    X = np.asarray(X)
    residuals = np.asarray(residuals).ravel()
    clusters = np.asarray(clusters).ravel()

    if X.shape[0] != len(residuals) or X.shape[0] != len(clusters):
        raise ValueError("X, residuals, and clusters must have same length")

    # Unique clusters
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)
    X.shape[1]

    if n_clusters < 2:
        # Fallback to HC0
        u = residuals[:, None] * X
        bread = linalg.inv(X.T @ X)
        meat = u.T @ u
        var = bread @ meat @ bread
        return np.sqrt(np.diag(var))

    # Cluster-robust variance
    XTX_inv = linalg.inv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))

    for cluster in unique_clusters:
        mask = clusters == cluster
        X_g = X[mask]
        e_g = residuals[mask]
        u_g = X_g.T @ e_g
        meat += np.outer(u_g, u_g)

    # Finite sample correction
    df_correction = (X.shape[0] / (X.shape[0] - X.shape[1])) * (n_clusters / (n_clusters - 1))

    var = XTX_inv @ meat @ XTX_inv * df_correction
    return np.sqrt(np.diag(var))

def multiple_testing_correction(
    pvals: np.ndarray,
    method: str = "bonferroni",
    alpha: float = 0.05,
) -> np.ndarray:
    """Apply multiple testing correction to p-values.

    Args:
        pvals: Array of p-values.
        method: "bonferroni", "holm", "bh" (Benjamini-Hochberg), "by" (Benjamini-Yekutieli).
        alpha: 仅为接口兼容保留：调整后的 p 值不依赖 alpha，
            显著性判定由调用方拿调整值与 alpha 自行比较。

    Returns:
        Adjusted p-values.
    """
    del alpha
    pvals = np.asarray(pvals, dtype=float)
    if len(pvals) == 0:
        return np.array([])

    # Handle NaN
    nan_mask = np.isnan(pvals)
    clean_pvals = pvals.copy()
    clean_pvals[nan_mask] = 1.0  # Most conservative

    n = len(clean_pvals)
    sorted_idx = np.argsort(clean_pvals)
    clean_pvals[sorted_idx]

    if method == "bonferroni":
        adjusted = np.minimum(clean_pvals * len(clean_pvals), 1.0)

    elif method == "holm":
        # Step-down Bonferroni
        adjusted = np.ones_like(clean_pvals)
        for i, idx in enumerate(sorted_idx):
            adjusted[idx] = min(1.0, clean_pvals[idx] * (n - i))
        # Ensure monotonicity
        for i in range(1, n):
            if adjusted[sorted_idx[i]] < adjusted[sorted_idx[i-1]]:
                adjusted[sorted_idx[i]] = adjusted[sorted_idx[i-1]]

    elif method in ("bh", "benjamini-hochberg", "fdr"):
        # Benjamini-Hochberg (FDR control)
        adjusted = np.ones_like(clean_pvals)
        for i in range(n-1, -1, -1):
            idx = sorted_idx[i]
            rank = i + 1
            adjusted[idx] = min(1.0, clean_pvals[idx] * n / rank)
        # Ensure monotonicity
        for i in range(1, n):
            if adjusted[sorted_idx[i]] < adjusted[sorted_idx[i-1]]:
                adjusted[sorted_idx[i]] = adjusted[sorted_idx[i-1]]

    elif method in ("by", "benjamini-yekutieli"):
        # Benjamini-Yekutieli (arbitrary dependence)
        harmonic = sum(1.0 / i for i in range(1, n + 1))
        adjusted = np.ones_like(clean_pvals)
        for i in range(n-1, -1, -1):
            idx = sorted_idx[i]
            rank = i + 1
            adjusted[idx] = min(1.0, clean_pvals[idx] * n * harmonic / rank)
        # Ensure monotonicity
        for i in range(1, n):
            if adjusted[sorted_idx[i]] < adjusted[sorted_idx[i-1]]:
                adjusted[sorted_idx[i]] = adjusted[sorted_idx[i-1]]

    else:
        raise ValueError(f"Unknown method: {method}. "
                         "Choose from: bonferroni, holm, bh, by")

    # Restore NaN
    result = adjusted.copy()
    result[nan_mask] = np.nan
    return result
def newey_west_se(
    X: np.ndarray,
    residuals: np.ndarray,
    lag: int = 1,
    kernel: str = "bartlett",
) -> np.ndarray:
    """Newey-West HAC standard errors.

    V_NW = (X'X)^-1 S (X'X)^-1
    where S = sum_{k=-L}^{L} w_k Gamma_k
    Gamma_k = sum_{t=k+1}^T x_t x_{t-k}' e_t e_{t-k}

    Args:
        X: Design matrix (n_samples, n_features).
        residuals: Residuals (n_samples,).
        lag: Maximum lag for autocorrelation.
        kernel: Kernel type ("bartlett", "uniform", "parzen").

    Returns:
        HAC standard errors (n_features,).
    """
    X = np.asarray(X)
    residuals = np.asarray(residuals).ravel()

    n, k = X.shape
    if lag < 0:
        raise ValueError("lag must be >= 0")
    if lag >= n:
        lag = n - 1

    # OLS variance (HC0)；lag == 0 时即为 White 标准误
    XTX_inv = linalg.inv(X.T @ X)
    ols_var = XTX_inv @ (X.T @ np.diag(residuals**2) @ X) @ XTX_inv

    if lag == 0:
        return np.sqrt(np.diag(ols_var))

    # Newey-West
    weighted_X = X * residuals[:, None]
    S = weighted_X.T @ weighted_X                      # Gamma_0

    for lag_idx in range(1, lag + 1):
        # Gamma_lag
        X_lagged = X[lag_idx:]
        X_current = X[:-lag_idx]
        res_lagged = residuals[lag_idx:]
        res_current = residuals[:-lag_idx]

        gamma_lag = (X_lagged * res_lagged[:, None]).T @ (X_current * res_current[:, None])
        weight = _kernel_weight(lag_idx, lag, kernel)
        S = S + weight * (gamma_lag + gamma_lag.T)

    # Newey-West variance
    nw_var = XTX_inv @ S @ XTX_inv

    # Finite sample correction
    df_correction = n / (n - k)
    nw_var = nw_var * df_correction

    return np.sqrt(np.diag(nw_var))


def autocorr_adjustment(
    series: np.ndarray,
    max_lag: int | None = None,
    method: str = "bartlett",
) -> float:
    """Compute effective sample size accounting for autocorrelation.

    n_eff = n / (1 + 2 * sum_{k=1}^{L} w_k * rho_k)

    Args:
        series: Time series data.
        max_lag: Maximum lag L (default: min(n//4, 20))；<= 0 表示不做修正。
        method: Kernel for autocorrelation weighting
            ("bartlett" / "uniform" / "parzen").

    Returns:
        Effective sample size (float).
    """
    series = np.asarray(series).ravel()
    series = series[~np.isnan(series)]
    n = len(series)

    if n < 4:
        return float(n)

    if max_lag is None:
        max_lag = min(n // 4, 20)
    max_lag = int(max_lag)
    if max_lag <= 0:
        return float(n)
    max_lag = min(max_lag, n - 1)

    if np.var(series, ddof=1) < 1e-12:
        return float(n)

    acf_sum = 0.0
    for k in range(1, max_lag + 1):
        corr = np.corrcoef(series[:-k], series[k:])[0, 1]
        if np.isnan(corr):
            corr = 0.0
        acf_sum += _kernel_weight(k, max_lag, method) * corr

    # 上界截到 n：序列最多与 iid 同等有效，避免负自相关把 n_eff 抬到 n 以上
    # 而高估显著性。
    return float(min(n, max(1.0, n / (1.0 + 2.0 * acf_sum))))
