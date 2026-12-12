"""尾部表现指标

实现：
- VaR / CVaR (Expected Shortfall)
- 最大回撤
- 偏度/峰度
- 下行风险指标
- 尾部依赖
- 极值理论指标"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats

from quant.backtest.performance import PerformanceEngine

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class TailMetricsConfig:
    """尾部指标配置"""

    confidence_levels: list[float] = field(default_factory=lambda: [0.95, 0.99, 0.995])
    var_method: str = (
        "historical"  # "historical", "parametric", "cornish_fisher", "evt"
    )
    tail_fraction: float = 0.1  # 尾部比例用于 EVT
    block_size: int = 22  # 块最大值法的块大小 (可选)
    min_periods: int = 60


@dataclass
class VaRResult:
    """VaR 结果"""

    confidence_level: float
    var: float  # 正值表示损失
    cvar: float  # CVaR / Expected Shortfall
    method: str
    n_observations: int
    exceedances: int  # 超过 VaR 的次数
    exceedance_ratio: float


@dataclass
class TailMetricsResult:
    """尾部指标结果"""

    # 基础统计
    mean: float
    std: float
    skewness: float
    kurtosis: float  # 超额峰度

    # 下行风险
    downside_vol: float
    semi_deviation: float
    downside_sharpe: float  # Sortino Ratio

    # VaR / CVaR
    var_results: list[VaRResult]

    # 最大回撤
    max_drawdown: float
    max_drawdown_duration: int
    current_drawdown: float
    drawdown_series: np.ndarray | None = None

    # 尾部依赖
    tail_dependence: dict[str, float] = field(default_factory=dict)

    # 极值理论
    evt_shape: float | None = None  # GPD 形状参数
    evt_scale: float | None = None
    evt_threshold: float | None = None

    # 统计检验
    jarque_bera_stat: float = 0.0
    jarque_bera_p: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "std": self.std,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "downside_vol": self.downside_vol,
            "semi_deviation": self.semi_deviation,
            "downside_sharpe": self.downside_sharpe,
            "var_results": [
                {
                    "confidence_level": v.confidence_level,
                    "var": v.var,
                    "cvar": v.cvar,
                    "method": v.method,
                    "n_observations": v.n_observations,
                    "exceedances": v.exceedances,
                    "exceedance_ratio": v.exceedance_ratio,
                }
                for v in self.var_results
            ],
            "max_drawdown": self.max_drawdown,
            "max_drawdown_duration": self.max_drawdown_duration,
            "current_drawdown": self.current_drawdown,
            "tail_dependence": self.tail_dependence,
            "evt_shape": self.evt_shape,
            "evt_scale": self.evt_scale,
            "evt_threshold": self.evt_threshold,
            "jarque_bera_stat": self.jarque_bera_stat,
            "jarque_bera_p": self.jarque_bera_p,
        }


def analyze_tail_performance(
    returns: pd.Series,
    config: TailMetricsConfig | None = None,
) -> TailMetricsResult:
    """尾部表现分析主函数"""
    config = config or TailMetricsConfig()
    returns = returns.dropna()

    if len(returns) < config.min_periods:
        raise ValueError(f"Insufficient data: {len(returns)} < {config.min_periods}")

    # 基础统计
    mean = returns.mean()
    std = returns.std(ddof=1)
    skewness = stats.skew(returns)
    kurtosis = stats.kurtosis(returns)  # 超额峰度

    # 下行风险
    negative_returns = returns[returns < 0]
    downside_vol = negative_returns.std(ddof=1) if len(negative_returns) > 1 else 0
    semi_deviation = np.sqrt(np.mean(np.minimum(returns - mean, 0) ** 2))
    downside_sharpe = PerformanceEngine.sortino_from_returns(returns)

    # VaR / CVaR
    var_results = []
    for cl in config.confidence_levels:
        var_res = _compute_var_cvar(returns, cl, config.var_method)
        var_results.append(var_res)

    # 最大回撤
    mdd, mdd_dur, curr_dd, dd_series = _compute_max_drawdown(returns)

    # 尾部依赖
    tail_dep = _compute_tail_dependence(returns, config.tail_fraction)

    # 极值理论的 EVT 指标。
    evt_shape, evt_scale, evt_thresh = _fit_evt_gpd(returns, config.tail_fraction)

    # Jarque-Bera 检验
    jb_stat, jb_p = stats.jarque_bera(returns)

    return TailMetricsResult(
        mean=float(mean),
        std=float(std),
        skewness=float(skewness),
        kurtosis=float(kurtosis),
        downside_vol=float(downside_vol),
        semi_deviation=float(semi_deviation),
        downside_sharpe=float(downside_sharpe),
        var_results=var_results,
        max_drawdown=float(mdd),
        max_drawdown_duration=mdd_dur,
        current_drawdown=float(curr_dd),
        drawdown_series=dd_series,
        tail_dependence=tail_dep,
        evt_shape=evt_shape,
        evt_scale=evt_scale,
        evt_threshold=evt_thresh,
        jarque_bera_stat=float(jb_stat),
        jarque_bera_p=float(jb_p),
    )


def _compute_var_cvar(
    returns: pd.Series,
    confidence: float,
    method: str,
) -> VaRResult:
    """计算 VaR 与 CVaR"""
    len(returns)
    alpha = 1 - confidence

    if method == "historical":
        # 历史模拟法
        var = -returns.quantile(alpha)
        tail = returns[returns <= -var]
        cvar = -tail.mean() if len(tail) > 0 else var
        method_name = "historical"

    elif method == "parametric":
        # 参数法假设收益服从正态分布。
        z = stats.norm.ppf(alpha)
        var = -(returns.mean() + z * returns.std(ddof=1))
        cvar = -(
            returns.mean()
            - returns.std(ddof=1) * stats.norm.pdf(stats.norm.ppf(alpha)) / alpha
        )
        method_name = "parametric_normal"

    elif method == "cornish_fisher":
        # Cornish-Fisher 展开修正峰度/偏度
        z = stats.norm.ppf(alpha)
        s = stats.skew(returns)
        k = stats.kurtosis(returns)
        z_cf = (
            z
            + (z**2 - 1) * s / 6
            + (z**3 - 3 * z) * k / 24
            - (2 * z**3 - 5 * z) * s**2 / 36
        )
        var = -(returns.mean() + z_cf * returns.std(ddof=1))
        # CVaR 近似
        cvar = var * 1.1
        method_name = "cornish_fisher"

    elif method == "evt":
        # 极值理论
        var, _ = _evt_var(returns, 1 - confidence)
        cvar = var * 1.2  # 近似
        method_name = "evt"

    else:
        raise ValueError(f"Unknown VaR method: {method}")

    var_val = max(0, float(var))
    cvar_val = max(0, float(cvar))

    # 违背测试
    exceedances = (returns < -var_val).sum()
    exceedance_ratio = exceedances / len(returns)

    return VaRResult(
        confidence_level=0.0,  # 将在外部设置
        var=var_val,
        cvar=cvar_val,
        method=method_name,
        n_observations=len(returns),
        exceedances=int(exceedances),
        exceedance_ratio=float(exceedance_ratio / (1 - confidence))
        if confidence < 1
        else 0,
    )


def _evt_var(returns: pd.Series, tail_prob: float) -> tuple[float, float]:
    """EVT 方法计算 VaR (使用 GPD)"""
    # 简化：使用峰值超阈值法
    threshold = returns.quantile(0.9)  # 上尾部阈值
    excesses = returns[returns > threshold] - threshold

    if len(excesses) < 10:
        return returns.quantile(1 - 0.05), 0.0

    # 简化：单矩估计 GPD 参数
    mean_excess = excesses.mean()
    var_excess = excesses.var(ddof=1)

    if var_excess <= 0:
        return returns.quantile(1 - 0.05), 0.0

    xi = 0.5 * (1 - mean_excess**2 / var_excess)  # 形状参数
    beta = 0.5 * mean_excess * (1 + mean_excess**2 / var_excess)  # 尺度参数

    if xi >= 0:
        var_evt = threshold + beta / xi * (
            (len(returns) * tail_prob / len(returns[returns > threshold]))
            ** (-xi)
            - 1
        )
    else:
        var_evt = threshold + beta / xi * (
            1
            - (len(returns) * tail_prob / len(returns[returns > threshold]))
            ** (-xi)
        )

    return max(0, var_evt), xi


def _compute_max_drawdown(returns: pd.Series) -> tuple[float, int, float, np.ndarray]:
    """计算最大回撤"""
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max

    max_dd = drawdown.min()

    # 最大回撤持续期
    dd_durations = []
    in_dd = False
    curr_dur = 0
    for dd in drawdown:
        if dd < 0:
            if not in_dd:
                in_dd = True
                curr_dur = 1
            else:
                curr_dur += 1
        else:
            if in_dd:
                dd_durations.append(curr_dur)
            in_dd = False
            curr_dur = 0
    if in_dd:
        dd_durations.append(curr_dur)

    max_dur = max(dd_durations) if dd_durations else 0
    drawdown.iloc[-1]

    return float(max_dd), max_dur, float(drawdown.iloc[-1]), drawdown.values


def _compute_tail_dependence(
    returns: pd.Series, tail_fraction: float
) -> dict[str, float]:
    """计算尾部依赖系数"""
    n = len(returns)
    k = int(n * tail_fraction)

    if k < 10:
        return {"lower": 0.0, "upper": 0.0}

    # 下尾部依赖
    lower_thresh = returns.quantile(tail_fraction)
    lower_tail = returns[returns <= lower_thresh]

    # 上尾部依赖
    upper_thresh = returns.quantile(1 - tail_fraction)
    upper_tail = returns[returns >= upper_thresh]

    # 简化：单变量尾部依赖近似
    return {
        "lower": float(len(lower_tail) / len(returns)),
        "upper": float(len(upper_tail) / len(returns)),
    }


def _fit_evt_gpd(
    returns: pd.Series, tail_fraction: float
) -> tuple[float | None, float | None, float | None]:
    """拟合广义帕累托分布 (GPD) 用于 EVT"""
    n = len(returns)
    k = int(n * tail_fraction)

    if k < 20:
        return None, None, None

    # 阈值选择：使用分位数
    threshold = np.percentile(returns, 100 * (1 - tail_fraction))
    excesses = returns[returns > threshold] - threshold

    if len(excesses) < 10:
        return None, None, None

    # 矩估计法
    mean_exc = excesses.mean()
    var_exc = excesses.var(ddof=1)

    if var_exc <= 0:
        return None, None, float(threshold)

    xi = 0.5 * (1 - mean_exc**2 / var_exc)
    beta = 0.5 * mean_exc * (1 + mean_exc**2 / var_exc)

    # 修正 xi
    if xi < -0.5:
        xi = -0.5
    elif xi > 0.5:
        xi = 0.5

    return float(xi), float(beta), float(threshold)


def compute_var(
    returns: pd.Series,
    confidence: float = 0.95,
    method: str = "historical",
) -> tuple[float, float]:
    """便捷函数：计算 VaR 与 CVaR"""
    TailMetricsConfig(var_method=method)
    result = _compute_var_cvar(returns, confidence, method)
    return result.var, result.cvar


def compute_max_drawdown(returns: pd.Series) -> tuple[float, int, float]:
    """便捷函数：计算最大回撤"""
    mdd, dur, curr, _ = _compute_max_drawdown(returns)
    return mdd, dur, curr


__all__ = [
    "TailMetricsConfig",
    "analyze_tail_performance",
    "TailMetricsResult",
    "VaRResult",
    "compute_var",
    "compute_max_drawdown",
]
