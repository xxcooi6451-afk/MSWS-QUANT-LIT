"""稳定性鲁棒性分析
实现：
- 因子 IC 时间序列稳定性
- 跨市场/板块稳定性
- 参数敏感性分析
- 制度变化鲁棒性
- 训练/验证/测试集一致性"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

ParamEvaluator = Callable[[str, float], pd.DataFrame]


@dataclass
class StabilityRobustnessConfig:
    """稳定性配置"""

    # 稳定性窗口
    rolling_window: int = 60
    min_periods: int = 20

    # 分段回测
    n_splits: int = 5
    test_size: float = 0.2
    gap: int = 5  # 训练测试间隔

    # 参数敏感性
    param_ranges: dict[str, tuple[float, float]] | None = None
    n_param_samples: int = 50

    # 制度检测
    regime_window: int = 120
    n_regimes: int = 3

    # 阈值
    stability_threshold: float = 0.5
    robustness_threshold: float = 0.6


@dataclass
class ICStabilityMetrics:
    """IC 稳定性指标"""

    ic_mean: float
    ic_std: float
    icir: float
    ic_positive_ratio: float

    # 时间序列稳定性
    ic_autocorr: float
    ic_half_life: float  # 半衰期
    rolling_icir_mean: float
    rolling_icir_std: float

    # 分段稳定性
    train_icir: float
    valid_icir: float
    test_icir: float
    oos_ratio: float  # out-of-sample / in-sample

    # 制度稳定性
    regime_icir: dict[str, float] = field(default_factory=dict)
    regime_stability: float = 0.0

    # 综合评分
    stability_score: float = 0.0  # 0-100

    def to_dict(self) -> dict[str, Any]:
        return {
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "icir": self.icir,
            "ic_positive_ratio": self.ic_positive_ratio,
            "ic_autocorr": self.ic_autocorr,
            "ic_half_life": self.ic_half_life,
            "rolling_icir_mean": self.rolling_icir_mean,
            "rolling_icir_std": self.rolling_icir_std,
            "train_icir": self.train_icir,
            "valid_icir": self.valid_icir,
            "test_icir": self.test_icir,
            "oos_ratio": self.oos_ratio,
            "regime_icir": self.regime_icir,
            "regime_stability": self.regime_stability,
            "stability_score": self.stability_score,
        }


@dataclass
class ParamSensitivityResult:
    """参数敏感性结果"""

    param_name: str
    param_range: tuple[float, float]
    icir_range: tuple[float, float]  # min, max
    icir_std: float
    sensitivity_score: float  # 0-1，越低越稳健
    best_param: float
    worst_param: float
    icir_curve: list[tuple[float, float]]  # (param, icir)

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_name": self.param_name,
            "param_range": self.param_range,
            "icir_range": self.icir_range,
            "icir_std": self.icir_std,
            "sensitivity_score": self.sensitivity_score,
            "best_param": self.best_param,
            "worst_param": self.worst_param,
            "icir_curve": self.icir_curve,
        }


@dataclass
class StabilityRobustnessResult:
    """稳定性鲁棒性分析结果"""

    factor_name: str

    # IC 稳定性
    ic_stability: ICStabilityMetrics

    # 参数敏感性
    param_sensitivity: list[ParamSensitivityResult]

    # 制度稳定性
    regime_stability_score: float
    regime_transitions: int

    # 综合评分
    overall_stability_score: float  # 0-100
    overall_robustness_score: float  # 0-100

    # 风险提示
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "ic_stability": self.ic_stability.to_dict(),
            "param_sensitivity": [p.to_dict() for p in self.param_sensitivity],
            "regime_stability_score": self.regime_stability_score,
            "regime_transitions": self.regime_transitions,
            "overall_stability_score": self.overall_stability_score,
            "overall_robustness_score": self.overall_robustness_score,
            "warnings": self.warnings,
        }


def analyze_stability_robustness(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    config: StabilityRobustnessConfig | None = None,
    factor_name: str = "factor",
    param_values: dict[str, list[float]] | None = None,
    param_evaluator: ParamEvaluator | None = None,
) -> StabilityRobustnessResult:
    """稳定性鲁棒性分析；参数扰动必须经求值器重算因子。"""
    config = config or StabilityRobustnessConfig()

    factor, returns = _align_factor_returns(factor_panel, forward_returns)

    # 计算每日 IC
    daily_ics = _compute_daily_ic(factor, returns)

    # 1. IC 稳定性分析
    ic_stability = _analyze_ic_stability(daily_ics, factor, returns, config)

    # 2. 参数敏感性分析
    param_sensitivity = []
    if param_values:
        if param_evaluator is None:
            raise ValueError("param_evaluator is required when param_values are provided")
        for param_name, values in param_values.items():
            sens = _analyze_param_sensitivity(
                param_name, values, factor, returns, config, param_evaluator
            )
            param_sensitivity.append(sens)

    # 3. 制度稳定性
    regime_score, n_transitions = _analyze_regime_stability(daily_ics, returns, config)

    # 4. 综合评分
    stability_score = _compute_stability_score(ic_stability, param_sensitivity)
    robustness_score = _compute_robustness_score(
        ic_stability, param_sensitivity, regime_score
    )

    # 5. 警告
    warnings = _generate_warnings(ic_stability, param_sensitivity, regime_score)

    return StabilityRobustnessResult(
        factor_name=factor_name,
        ic_stability=ic_stability,
        param_sensitivity=param_sensitivity,
        regime_stability_score=regime_score,
        regime_transitions=n_transitions,
        overall_stability_score=stability_score,
        overall_robustness_score=robustness_score,
        warnings=warnings,
    )


def _align_factor_returns(
    factor: pd.DataFrame, returns: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    common_dates = factor.index.intersection(returns.index)
    common_assets = factor.columns.intersection(returns.columns)
    return factor.loc[common_dates, common_assets], returns.loc[
        common_dates, common_assets
    ]


def _compute_daily_ic(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
) -> pd.Series:
    """计算每日 IC"""
    ics = []
    dates = []

    for date in factor.index:
        f = factor.loc[date].dropna()
        r = returns.loc[date].dropna()
        common = f.index.intersection(r.index)

        if len(common) >= 10:
            ic = f[common].corr(r[common], method="spearman")
            if not np.isnan(ic):
                ics.append(ic)
                dates.append(date)

    return pd.Series(ics, index=dates, name="ic")


def _safe_icir(values: np.ndarray) -> float:
    if len(values) < 10:
        return 0
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    return mean / std if std > 0 else 0


def _rolling_icir_stats(ics: np.ndarray, window: int) -> tuple[float, float]:
    rolling_icir = []
    for i in range(window, len(ics)):
        window_ics = ics[i - window : i]
        w_mean = np.mean(window_ics)
        w_std = np.std(window_ics, ddof=1)
        if w_std > 0:
            rolling_icir.append(w_mean / w_std)
    mean = np.mean(rolling_icir) if rolling_icir else 0
    std = np.std(rolling_icir, ddof=1) if len(rolling_icir) > 1 else 0
    return mean, std


def _split_icir_stats(ics: np.ndarray) -> tuple[float, float, float, float]:
    n = len(ics)
    train_end = int(n * 0.6)
    valid_end = int(n * 0.8)
    train_icir = _safe_icir(ics[:train_end])
    valid_icir = _safe_icir(ics[train_end:valid_end])
    test_icir = _safe_icir(ics[valid_end:])
    is_icir = _safe_icir(ics[:valid_end])
    oos_ratio = test_icir / is_icir if is_icir != 0 else 0
    return train_icir, valid_icir, test_icir, oos_ratio


def _ic_stability_score(
    *,
    icir: float,
    ic_pos_ratio: float,
    rolling_icir_mean: float,
    rolling_icir_std: float,
    oos_ratio: float,
    train_icir: float,
    valid_icir: float,
    test_icir: float,
) -> float:
    score: float = 0.0
    score += min(30, max(0, icir * 10))  # ICIR 贡献
    score += min(20, max(0, ic_pos_ratio * 20))  # 正 IC 比例
    score += min(
        20, max(0, (1 - rolling_icir_std / (abs(rolling_icir_mean) + 1e-8)) * 20)
    )  # 滚动稳定
    score += min(15, max(0, oos_ratio * 15))  # OOS 表现
    score += min(
        15,
        max(
            0,
            (
                1
                - np.std([train_icir, valid_icir, test_icir])
                / (abs(np.mean([train_icir, valid_icir, test_icir])) + 1e-8)
            )
            * 15,
        ),
    )  # 分段一致性
    return score


def _analyze_ic_stability(
    daily_ics: pd.Series,
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    config: StabilityRobustnessConfig,
) -> ICStabilityMetrics:
    """分析 IC 稳定性"""
    del factor, returns
    ics = daily_ics.dropna().values

    if len(ics) < config.min_periods:
        return ICStabilityMetrics(
            ic_mean=0,
            ic_std=0,
            icir=0,
            ic_positive_ratio=0,
            ic_autocorr=0,
            ic_half_life=0,
            rolling_icir_mean=0,
            rolling_icir_std=0,
            train_icir=0,
            valid_icir=0,
            test_icir=0,
            oos_ratio=0,
            stability_score=0,
        )

    ic_mean = np.mean(ics)
    ic_std = np.std(ics, ddof=1)
    icir = ic_mean / ic_std if ic_std > 0 else 0
    ic_pos_ratio = np.mean(ics > 0)

    ic_autocorr = np.corrcoef(ics[:-1], ics[1:])[0, 1] if len(ics) > 1 else 0
    if np.isnan(ic_autocorr):
        ic_autocorr = 0

    if abs(ic_autocorr) > 0.01:
        ic_half_life = -np.log(2) / np.log(abs(ic_autocorr))
    else:
        ic_half_life = 1.0

    rolling_icir_mean, rolling_icir_std = _rolling_icir_stats(
        ics, config.rolling_window
    )
    train_icir, valid_icir, test_icir, oos_ratio = _split_icir_stats(ics)
    score = _ic_stability_score(
        icir=icir,
        ic_pos_ratio=ic_pos_ratio,
        rolling_icir_mean=rolling_icir_mean,
        rolling_icir_std=rolling_icir_std,
        oos_ratio=oos_ratio,
        train_icir=train_icir,
        valid_icir=valid_icir,
        test_icir=test_icir,
    )
    regime_icir: dict[str, float] = {}
    regime_stability = 0.0

    return ICStabilityMetrics(
        ic_mean=float(ic_mean),
        ic_std=float(ic_std),
        icir=float(icir),
        ic_positive_ratio=float(ic_pos_ratio),
        ic_autocorr=float(ic_autocorr),
        ic_half_life=float(ic_half_life),
        rolling_icir_mean=float(rolling_icir_mean),
        rolling_icir_std=float(rolling_icir_std),
        train_icir=float(train_icir),
        valid_icir=float(valid_icir),
        test_icir=float(test_icir),
        oos_ratio=float(oos_ratio),
        regime_icir=regime_icir,
        regime_stability=float(regime_stability),
        stability_score=float(score),
    )


def _analyze_param_sensitivity(
    param_name: str,
    param_values: list[float],
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    config: StabilityRobustnessConfig,
    param_evaluator: ParamEvaluator,
) -> ParamSensitivityResult:
    """逐参数重算因子及 ICIR，禁止以随机值替代实证结果。"""
    del factor, config
    if not param_values:
        raise ValueError(f"param_values must not be empty for {param_name}")
    icir_values = []

    for value in param_values:
        param_factor = param_evaluator(param_name, value)
        if not isinstance(param_factor, pd.DataFrame):
            raise TypeError(
                "param_evaluator must return a pandas DataFrame for "
                f"{param_name}={value}; got {type(param_factor).__name__}"
            )
        aligned_factor, aligned_returns = _align_factor_returns(param_factor, returns)
        daily_ics = _compute_daily_ic(aligned_factor, aligned_returns)
        icir_values.append(float(_safe_icir(daily_ics.dropna().to_numpy())))

    icir_min = min(icir_values)
    icir_max = max(icir_values)
    icir_std = np.std(icir_values, ddof=1) if len(icir_values) > 1 else 0
    sensitivity = (
        icir_std / (np.mean(icir_values) + 1e-8) if np.mean(icir_values) > 0 else 1
    )

    best_idx = np.argmax(icir_values)
    worst_idx = np.argmin(icir_values)

    return ParamSensitivityResult(
        param_name=param_name,
        param_range=(min(param_values), max(param_values)),
        icir_range=(icir_min, icir_max),
        icir_std=float(icir_std),
        sensitivity_score=float(min(1.0, sensitivity)),
        best_param=param_values[best_idx],
        worst_param=param_values[worst_idx],
        icir_curve=list(zip(param_values, icir_values, strict=False)),
    )


def _analyze_regime_stability(
    daily_ics: pd.Series,
    returns: pd.DataFrame,
    config: StabilityRobustnessConfig,
) -> tuple[float, int]:
    """分析制度稳定性"""
    # 简化：使用收益率聚类检测制度
    market_ret = returns.mean(axis=1)
    window = config.regime_window

    if len(market_ret) < window * 2:
        return 0.5, 0

    # 滚动波动率作为制度代理
    roll_vol = market_ret.rolling(window).std()

    # 简化：单制度划分：高波动/低波动
    vol_threshold = roll_vol.median()
    regimes = (roll_vol > vol_threshold).astype(int)

    # 统计转换
    transitions = (regimes.diff() != 0).sum()

    # 各制度下的 ICIR
    regime_icirs = []
    for regime_val in [0, 1]:
        mask = regimes == regime_val
        if mask.sum() > 20:
            regime_ics = daily_ics[mask]
            m = regime_ics.mean()
            s = regime_ics.std(ddof=1)
            regime_icirs.append(m / s if s > 0 else 0)

    if len(regime_icirs) == 2:
        regime_diff = abs(regime_icirs[0] - regime_icirs[1])
        regime_score = max(0, 1 - regime_diff / (abs(np.mean(regime_icirs)) + 1e-8))
    else:
        regime_score = 0.5

    return float(regime_score), int(transitions)


def _compute_stability_score(
    ic_stability: ICStabilityMetrics,
    param_sensitivity: list[ParamSensitivityResult],
) -> float:
    """计算稳定性评分"""
    score = ic_stability.stability_score

    # 参数敏感性惩罚
    if param_sensitivity:
        avg_sens = np.mean([p.sensitivity_score for p in param_sensitivity])
        score *= 1 - avg_sens * 0.3

    return float(min(100, max(0, score)))


def _compute_robustness_score(
    ic_stability: ICStabilityMetrics,
    param_sensitivity: list[ParamSensitivityResult],
    regime_score: float,
) -> float:
    """计算鲁棒性评分"""
    score: float = 0.0
    score += ic_stability.stability_score * 0.4
    score += regime_score * 100 * 0.3

    if param_sensitivity:
        avg_sens = np.mean([p.sensitivity_score for p in param_sensitivity])
        score += (1 - avg_sens) * 100 * 0.3
    else:
        score += 30.0

    return float(min(100, max(0, score)))


def _generate_warnings(
    ic_stability: ICStabilityMetrics,
    param_sensitivity: list[ParamSensitivityResult],
    regime_score: float,
) -> list[str]:
    """生成风险提示"""
    warnings = []

    if ic_stability.icir < 1.0:
        warnings.append(f"Low ICIR: {ic_stability.icir:.2f} < 1.0")

    if ic_stability.ic_positive_ratio < 0.55:
        warnings.append(f"Low IC positive ratio: {ic_stability.ic_positive_ratio:.2f}")

    if ic_stability.oos_ratio < 0.5:
        warnings.append(
            f"Poor OOS performance: OOS/IS ratio = {ic_stability.oos_ratio:.2f}"
        )

    if ic_stability.rolling_icir_std > abs(ic_stability.rolling_icir_mean):
        warnings.append("High rolling ICIR volatility")

    warnings.extend(
        f"High parameter sensitivity: {p.param_name} (score={p.sensitivity_score:.2f})"
        for p in param_sensitivity
        if p.sensitivity_score > 0.5
    )

    if regime_score < 0.5:
        warnings.append("Low regime stability")

    return warnings


__all__ = [
    "StabilityRobustnessConfig",
    "analyze_stability_robustness",
    "StabilityRobustnessResult",
    "ICStabilityMetrics",
    "ParamSensitivityResult",
]
