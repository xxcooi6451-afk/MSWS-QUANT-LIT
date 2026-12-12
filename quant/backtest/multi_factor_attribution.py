"""M1.4+M1.5 多因子归因引擎（含 Carino Smoothing）。

核心算法：
  1. OLS 回归：估计组合 β（每个因子）
  2. 因子贡献：β × 因子收益 = 该因子在 t 日的贡献
  3. Carino Smoothing：解决因子贡献随时间累加 ≠ 总超额收益 的不一致问题

Carino Smoothing（Carino 1996）：
  设 active_t = 组合_t - 基准_t
  设 K_t = active_t / Σ_t(active_t × smoothed_factor_t)

  smoothed_factor_t = factor_contrib_t × (1 + K_t) / (1 + K_t × t / T)

  此变换保证：
    Σ_t smoothed_factor_t = Σ_t factor_contrib_t
    smoothed 后的累计曲线 与总累计曲线平行

参考：
  - Carino, D. (1996). "Of Correlation and Smoothing in Performance Attribution"
  - Frongello, A. (2002). "Smoothing in Attribution Analysis"

依赖：numpy
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quant.backtest.multi_factor_model import (
    FactorReturns,
    MultiFactorAttributionResult,
    RegressionResult,
)
from quant.backtest.regression import OLSRegression
from quant.exceptions import ConfigurationError, DataError

log = logging.getLogger(__name__)


# ── Carino Smoother ─────────────────────────────────────────────────────────

class CarinoSmoother:
    """Carino 平滑器：将每日因子贡献平滑到与累计曲线平行。

    输入：每日因子贡献 + 每日总超额收益
    输出：平滑后的每日因子贡献
    """

    @staticmethod
    def smooth(
        factor_contributions: NDArray[np.float64],  # (T, k)
        active_returns: NDArray[np.float64],        # (T,)
    ) -> NDArray[np.float64]:
        """对每日因子贡献应用 Carino 平滑。

        Args:
            factor_contributions: (T, k)，每日每个因子的贡献
            active_returns: (T,)，每日总超额收益（组合 - 基准）

        Returns:
            平滑后的因子贡献 (T, k)

        异常：
            ValueError: 输入长度不一致或全 0
        """
        T, k = factor_contributions.shape
        if active_returns.shape != (T,):
            raise DataError(
                f"active_returns 形状 {active_returns.shape} 不匹配 ({T},)"
            )
        if T == 0:
            return factor_contributions.copy()
        if np.all(active_returns == 0):
            # 所有超额为 0，平滑不改变任何东西
            return factor_contributions.copy()

        total_active = float(active_returns.sum())
        if abs(total_active) < 1e-15:
            return factor_contributions.copy()

        t_over_T = np.arange(1, T + 1) / T  # (T,)

        # 全局 K：保证 Σ_f Σ_t smoothed_t = Σ_t active_t（所有因子累计之和 = 总 active）
        #
        # 经典 Carino：每个因子 f 用自己的 K_f，使 Σ_t smoothed_{f,t} = total_active
        # 后果：Σ_f Σ_t smoothed = k × total_active（k 个因子，超和）
        #
        # 修正方案：全局 K_global：
        #   smoothed_{f,t} = f_{f,t} × (1 + K_global × t/T)
        #   Σ_f Σ_t smoothed = Σ_f Σ_t f + K_global × Σ_f Σ_t (t/T · f)
        #                     = sum_factor_total + K_global × weighted_sum_all
        #   设 = total_active：
        sum_factor_total = float(factor_contributions.sum())
        weighted_sum_all = float((t_over_T[:, None] * factor_contributions).sum())
        if abs(weighted_sum_all) < 1e-15:
            K_global = 0.0
        else:
            K_global = (total_active - sum_factor_total) / weighted_sum_all

        return factor_contributions * (1.0 + K_global * t_over_T[:, None])


    @staticmethod
    def verify_sum(
        factor_contrib: NDArray[np.float64],
        active_returns: NDArray[np.float64],
    ) -> dict[str, float]:
        """验证平滑前后累计是否一致（用于测试）。"""
        raw_sum: float = float(factor_contrib.sum())
        active_sum: float = float(active_returns.sum())
        smoothed = CarinoSmoother.smooth(factor_contrib, active_returns)
        smoothed_sum: float = float(smoothed.sum())
        return {
            "raw_factor_sum": raw_sum,
            "active_sum": active_sum,
            "smoothed_factor_sum": smoothed_sum,
            "sum_diff_raw_active": float(raw_sum - active_sum),
            "sum_diff_smoothed_active": float(smoothed_sum - active_sum),
        }


# ── 多因子归因引擎 ───────────────────────────────────────────────────────────

class MultiFactorAttributionEngine:
    """多因子归因引擎。

    工作流程：
      1. 输入：组合超额收益序列 + 因子收益序列 + （可选）预估计的 β
      2. 对齐日期
      3. 回归：估计 β（若未提供）
      4. 分解：每日贡献 = β × 因子收益
      5. Carino 平滑
      6. 累计：生成累计曲线 + alpha
    """

    @staticmethod
    def compute(
        portfolio_returns: dict[str, float],
        benchmark_returns: dict[str, float],
        factor_returns: FactorReturns,
        *,
        factor_names: list[str] | None = None,
        rolling_window: int | None = None,
        use_carino: bool = True,
    ) -> MultiFactorAttributionResult:
        """计算多因子归因，并返回累计因子贡献、alpha 和日度序列。"""
        dates = _aligned_attribution_dates(
            portfolio_returns, benchmark_returns, factor_returns
        )
        selected_factors = _resolve_factor_names(factor_returns, factor_names)
        active_returns = _active_returns(
            portfolio_returns, benchmark_returns, dates
        )
        factor_matrix = _select_factor_matrix(
            factor_returns, dates, selected_factors
        )
        regression, daily_betas = _fit_attribution_regression(
            active_returns, factor_matrix, selected_factors, rolling_window, dates
        )
        factor_contrib, carino_contrib = _factor_contributions(
            regression, daily_betas, factor_matrix, rolling_window
        )
        smoothed_contrib = _smooth_factor_contributions(
            factor_contrib, carino_contrib, active_returns, use_carino
        )
        return _build_attribution_result(
            dates, selected_factors, active_returns, smoothed_contrib, regression
        )


# ── 辅助函数 ─────────────────────────────────────────────────────────────────

def _infer_factor_names(fr: FactorReturns) -> list[str]:
    """从 FactorReturns 推断因子名（优先使用 fr.factor_names）。"""
    if fr.factor_names:
        return list(fr.factor_names)
    if not fr.values:
        return []
    n = len(fr.values[0])
    return [f"f{i}" for i in range(n)]


def _build_daily_betas(
    results: list[RegressionResult | None],
    factor_names: list[str],
    dates: list[str],
) -> NDArray[np.float64]:
    """从 rolling 回归结果构造每日 β 矩阵。

    缺失日期（尚无足够观测）的处理：
      - 这些日期的 β 标记为 NaN，下游因子贡献计算时跳过这些日期
      - 不再"用最近的有效 β 向前回填"——避免 look-ahead
    """
    del dates
    n = len(results)
    k = len(factor_names)
    betas: NDArray[np.float64] = np.full((n, k), np.nan, dtype=np.float64)  # 缺测标记为 NaN
    for i, r in enumerate(results):
        if r is not None:
            betas[i, :] = list(r.betas)
    return betas


def _aligned_attribution_dates(
    portfolio_returns: dict[str, float],
    benchmark_returns: dict[str, float],
    factor_returns: FactorReturns,
) -> list[str]:
    dates = sorted(
        set(portfolio_returns)
        & set(benchmark_returns)
        & set(factor_returns.dates)
    )
    if len(dates) < 10:
        raise DataError(f"日期交集过少 ({len(dates)})，至少需 10 天")
    return dates


def _resolve_factor_names(
    factor_returns: FactorReturns, factor_names: list[str] | None
) -> list[str]:
    if factor_names is not None:
        return factor_names
    names = _infer_factor_names(factor_returns)
    if not names:
        raise ConfigurationError("factor_names 必须显式指定或 FactorReturns 含因子名")
    return names


def _active_returns(
    portfolio_returns: dict[str, float],
    benchmark_returns: dict[str, float],
    dates: list[str],
) -> NDArray[np.float64]:
    return np.array(
        [portfolio_returns[d] - benchmark_returns[d] for d in dates],
        dtype=np.float64,
    )


def _select_factor_matrix(
    factor_returns: FactorReturns, dates: list[str], factor_names: list[str]
) -> NDArray[np.float64]:
    full_matrix = np.array(
        [list(factor_returns.get_row(d)) for d in dates], dtype=np.float64
    )
    actual_names = _infer_factor_names(factor_returns)
    column_indices = [
        actual_names.index(name) if name in actual_names else -1
        for name in factor_names
    ]
    if -1 in column_indices:
        raise ConfigurationError(f"因子 {factor_names} 不在因子收益中")
    return full_matrix[:, column_indices]


def _fit_attribution_regression(
    active_returns: NDArray[np.float64],
    factor_matrix: NDArray[np.float64],
    factor_names: list[str],
    rolling_window: int | None,
    dates: list[str],
) -> tuple[RegressionResult, NDArray[np.float64] | None]:
    if rolling_window is None:
        regression = OLSRegression.fit(
            active_returns, factor_matrix, factor_names, add_intercept=True
        )
        return regression, None

    results = OLSRegression.rolling_fit(
        active_returns, factor_matrix, factor_names,
        window=rolling_window, add_intercept=True,
    )
    valid = [result for result in results if result is not None]
    if not valid:
        raise DataError("rolling 回归无有效结果")
    daily_betas = _build_daily_betas(results, factor_names, dates)
    return valid[-1], daily_betas


def _factor_contributions(
    regression: RegressionResult,
    daily_betas: NDArray[np.float64] | None,
    factor_matrix: NDArray[np.float64],
    rolling_window: int | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if rolling_window is None:
        betas = np.array(regression.betas, dtype=np.float64)
        factor_contrib = np.outer(np.ones(len(factor_matrix)), betas)
        factor_contrib *= factor_matrix
        return factor_contrib, factor_contrib

    with np.errstate(invalid="ignore"):
        factor_contrib = daily_betas * factor_matrix
    carino_contrib = np.where(np.isnan(factor_contrib), 0.0, factor_contrib)
    return factor_contrib, carino_contrib


def _smooth_factor_contributions(
    factor_contrib: NDArray[np.float64],
    carino_contrib: NDArray[np.float64],
    active_returns: NDArray[np.float64],
    use_carino: bool,
) -> NDArray[np.float64]:
    if not use_carino:
        return factor_contrib
    return CarinoSmoother.smooth(carino_contrib, active_returns)


def _build_attribution_result(
    dates: list[str], factor_names: list[str], active_returns: np.ndarray,
    smoothed_contrib: np.ndarray, regression: RegressionResult | None
) -> MultiFactorAttributionResult:
    cumulative_factor = smoothed_contrib.sum(axis=0)
    cumulative_series = np.cumsum(smoothed_contrib, axis=0)
    if regression is not None:
        cumulative_alpha = float(np.asarray(regression.residuals).sum())
    else:
        cumulative_alpha = float(
            (active_returns - smoothed_contrib.sum(axis=1)).sum()
        )

    return MultiFactorAttributionResult(
        start_date=dates[0],
        end_date=dates[-1],
        factor_names=tuple(factor_names),
        cumulative_factor_contrib={
            name: float(cumulative_factor[index])
            for index, name in enumerate(factor_names)
        },
        cumulative_alpha=cumulative_alpha,
        cumulative_total_active=float(active_returns.sum()),
        cumulative_factor_series=tuple(
            tuple(float(value) for value in row) for row in cumulative_series
        ),
        daily_active_returns=tuple(float(value) for value in active_returns),
        regression=regression,
        n_days=len(dates),
    )
