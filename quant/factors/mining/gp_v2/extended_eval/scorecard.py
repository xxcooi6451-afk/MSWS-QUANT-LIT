"""因子评分卡
实现：
- 多维度评分体系
- 等级划分
- 可视化数据结构
- 因子诊断报告
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class ScorecardQuality(Enum):
    """因子质量等级"""

    STRONG = "strong"  # 优秀
    WATCH = "watch"  # 关注
    WEAK = "weak"  # 弱
    INVALID = "invalid"  # 无效


@dataclass
class ScorecardConfig:
    """评分卡配置"""

    # 权重配置
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "icir": 0.25,
            "stability": 0.20,
            "turnover": 0.15,
            "decay": 0.10,
            "crowding": 0.10,
            "beta_neutral": 0.10,
            "tail_risk": 0.10,
        }
    )

    # 阈值
    thresholds: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "icir": {"strong": 2.0, "watch": 1.0, "weak": 0.5},
            "stability": {"strong": 0.7, "watch": 0.5, "weak": 0.3},
            "turnover": {"strong": 0.2, "watch": 0.4, "weak": 0.6},  # 越低越好
            "decay": {"strong": 0.8, "watch": 0.6, "weak": 0.4},
            "crowding": {"strong": 0.3, "watch": 0.5, "weak": 0.7},  # 越低越好
            "beta_neutral": {"strong": 0.8, "watch": 0.6, "weak": 0.4},
            "tail_risk": {"strong": 0.7, "watch": 0.5, "weak": 0.3},
        }
    )

    # 评分映射
    score_mapping: dict[str, int] = field(
        default_factory=lambda: {
            "strong": 100,
            "watch": 70,
            "weak": 40,
            "invalid": 10,
        }
    )


@dataclass
class DimensionScore:
    """单维度评分"""

    dimension: str
    raw_value: float
    normalized_score: float  # 0-100
    quality: ScorecardQuality
    weight: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "raw_value": self.raw_value,
            "normalized_score": self.normalized_score,
            "quality": self.quality.value,
            "weight": self.weight,
            "details": self.details,
        }


@dataclass
class FactorScorecard:
    """因子评分卡"""

    factor_name: str
    category: str = ""

    # 各维度评分
    dimension_scores: list[DimensionScore] = field(default_factory=list)

    # 总分
    total_score: float = 0.0
    overall_quality: ScorecardQuality = ScorecardQuality.INVALID

    # 详细指标
    metrics: dict[str, Any] = field(default_factory=dict)

    # 诊断
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    # 元数据
    evaluated_at: str = ""
    evaluator_version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "category": self.category,
            "total_score": self.total_score,
            "overall_quality": self.overall_quality.value,
            "dimension_scores": [d.to_dict() for d in self.dimension_scores],
            "metrics": self.metrics,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "recommendations": self.recommendations,
            "evaluated_at": self.evaluated_at,
            "evaluator_version": self.evaluator_version,
        }

    def to_json(self) -> str:
        import json

        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def _compute_dimension_scores(
    metrics: dict[str, Any], config: ScorecardConfig
) -> list[DimensionScore]:
    return [
        _score_icir(metrics.get("icir", 0), config),
        _score_stability(metrics.get("stability", 0), config),
        _score_turnover(metrics.get("turnover", 0), config),
        _score_decay(metrics.get("decay", 0), config),
        _score_crowding(metrics.get("crowding", 0), config),
        _score_beta_neutral(metrics.get("beta_neutral", 0), config),
        _score_tail_risk(metrics.get("tail_risk", 0), config),
    ]


def generate_factor_scorecard(
    factor_name: str,
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    price_panel: pd.DataFrame | None = None,
    volume_panel: pd.DataFrame | None = None,
    market_returns: pd.Series | None = None,
    peer_factors: pd.DataFrame | None = None,
    config: ScorecardConfig | None = None,
    extended_metrics: dict[str, Any] | None = None,
) -> FactorScorecard:
    """生成因子评分卡主函数

    Args:
        factor_name: 因子名称
        factor_panel: 因子面板
        forward_returns: 前瞻收益率
        price_panel: 价格面板 (用于换手率)
        volume_panel: 成交量面板 (用于容量)
        market_returns: 市场收益率 (用于 β 中性化)
        peer_factors: 同类因子面板 (用于拥挤度)
        config: 评分卡配置
        extended_metrics: 预计算的扩展指标 (可选，加快计算)

    Returns:
        FactorScorecard
    """
    from datetime import datetime

    config = config or ScorecardConfig()

    # 计算各维度指标
    metrics = _compute_all_metrics(
        factor_name,
        factor_panel,
        forward_returns,
        price_panel,
        volume_panel,
        market_returns,
        peer_factors,
        extended_metrics,
    )

    dimension_scores = _compute_dimension_scores(metrics, config)

    # 计算总分
    total_score = sum(d.normalized_score * d.weight for d in dimension_scores)

    # 确定整体质量
    if total_score >= 80:
        overall_quality = ScorecardQuality.STRONG
    elif total_score >= 60:
        overall_quality = ScorecardQuality.WATCH
    elif total_score >= 40:
        overall_quality = ScorecardQuality.WEAK
    else:
        overall_quality = ScorecardQuality.INVALID

    # 生成诊断
    strengths, weaknesses, recommendations = _generate_diagnosis(
        dimension_scores, metrics
    )

    return FactorScorecard(
        factor_name=factor_name,
        dimension_scores=dimension_scores,
        total_score=round(total_score, 2),
        overall_quality=overall_quality,
        metrics=metrics,
        strengths=strengths,
        weaknesses=weaknesses,
        recommendations=recommendations,
        evaluated_at=datetime.now().isoformat(),
    )


def _daily_spearman_ics(
    factor: pd.DataFrame, returns: pd.DataFrame
) -> list[float]:
    daily_ics = []
    for date in factor.index:
        f = factor.loc[date].dropna()
        r = returns.loc[date].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 10:
            continue
        ic = f[common].corr(r[common], method="spearman")
        if not np.isnan(ic):
            daily_ics.append(ic)
    return daily_ics


def _turnover_metric(
    factor: pd.DataFrame, price_panel: pd.DataFrame | None
) -> float:
    if price_panel is None:
        return 0.5
    common_dates = factor.index.intersection(price_panel.index)
    common_assets = factor.columns.intersection(price_panel.columns)
    if len(common_dates) <= 5 or len(common_assets) <= 5:
        return 1.0
    f_sub = factor.loc[common_dates, common_assets]
    ranks = f_sub.rank(axis=1, method="first")
    n = len(common_assets)
    long = ranks >= n * 0.8
    short = ranks <= n * 0.2
    weights = pd.DataFrame(0.0, index=f_sub.index, columns=f_sub.columns)
    weights[long] = 1.0 / long.sum(axis=1).replace(0, np.nan)
    weights[short] = -1.0 / short.sum(axis=1).replace(0, np.nan)
    weights = weights.div(weights.abs().sum(axis=1), axis=0).fillna(0)
    turnover = weights.diff().abs().sum(axis=1) / 2
    return float(turnover.mean())


def _crowding_metric(
    factor_name: str,
    factor_panel: pd.DataFrame,
    peer_factors: pd.DataFrame | None,
) -> float | None:
    if peer_factors is None or len(peer_factors.columns) == 0:
        return 0.3
    common_dates = factor_panel.index.intersection(peer_factors.index)
    if len(common_dates) <= 20:
        return None
    f1 = factor_panel.loc[common_dates, factor_name]
    corrs = []
    for col in peer_factors.columns:
        f2 = peer_factors.loc[common_dates, col]
        corr = f1.corr(f2, method="spearman")
        if not np.isnan(corr):
            corrs.append(abs(corr))
    return np.mean(corrs) if corrs else 0


def _beta_neutral_metric(
    factor: pd.DataFrame, market_returns: pd.Series | None
) -> float | None:
    if market_returns is None:
        return 0.5
    common = factor.index.intersection(market_returns.index)
    if len(common) <= 30:
        return None
    f_common = factor.loc[common].mean(axis=1)
    m_common = market_returns.loc[common]
    X = np.column_stack([np.ones(len(m_common)), m_common])
    try:
        beta = np.linalg.lstsq(X, f_common, rcond=None)[0][1]
        return float(max(0, 1 - abs(beta) / 2))
    except Exception:
        return 0.5


def _ic_summary_metrics(daily_ics: list[float]) -> dict[str, Any]:
    if not daily_ics:
        return {"icir": 0, "stability": 0}
    ics = np.array(daily_ics)
    metrics = {
        "icir": np.mean(ics) / np.std(ics) if np.std(ics) > 0 else 0,
        "ic_mean": np.mean(ics),
        "ic_std": np.std(ics),
        "ic_positive_ratio": np.mean(ics > 0),
    }
    if len(daily_ics) > 20:
        rolling = np.convolve(ics, np.ones(20) / 20, mode="valid")
        metrics["stability"] = 1 - np.std(rolling) / (
            np.abs(np.mean(ics)) + 1e-8
        )
    else:
        metrics["stability"] = 0
    return metrics


def _decay_metric(daily_ics: list[float]) -> float:
    if len(daily_ics) <= 30:
        return 0.5
    ics_arr = np.array(daily_ics)
    max_lag = min(60, len(ics_arr) - 1)
    lag_ics = []
    for lag in range(1, max_lag + 1):
        if lag < len(ics_arr):
            valid = ics_arr[:-lag] * ics_arr[lag:]
            if len(valid) > 10:
                lag_ics.append(float(np.corrcoef(ics_arr[:-lag], ics_arr[lag:])[0, 1]))
            else:
                lag_ics.append(0.0)
        if lag_ics and lag_ics[0] != 0:
            normalized = np.clip(np.array(lag_ics) / lag_ics[0], 0, 1)
            return float(np.trapezoid(normalized) / len(normalized))
        return 0.5
        return 0
    return 0.5


def _tail_risk_metric(daily_ics: list[float]) -> float:
    if len(daily_ics) <= 30:
        return 0.5
    ics_arr = np.array(daily_ics)
    neg = ics_arr[ics_arr < 0]
    if len(neg) <= 5:
        return 0.5
    downside = np.std(neg)
    upside = np.std(ics_arr[ics_arr > 0]) if np.any(ics_arr > 0) else 1
    return max(0, 1 - downside / (upside + 1e-8))


def _compute_all_metrics(
    factor_name: str,
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    price_panel: pd.DataFrame | None,
    volume_panel: pd.DataFrame | None,
    market_returns: pd.Series | None,
    peer_factors: pd.DataFrame | None,
    extended_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """计算所有评分所需指标"""
    del volume_panel
    metrics = {}

    # 如果提供了预计算指标，直接使用
    if extended_metrics:
        metrics.update(extended_metrics)

    # 对齐数据
    common_dates = factor_panel.index.intersection(forward_returns.index)
    common_assets = factor_panel.columns.intersection(forward_returns.columns)

    factor = factor_panel.loc[common_dates, common_assets]
    returns = forward_returns.loc[common_dates, common_assets]

    daily_ics = _daily_spearman_ics(factor, returns)
    metrics.update(_ic_summary_metrics(daily_ics))
    metrics["turnover"] = _turnover_metric(factor, price_panel)
    metrics["decay"] = _decay_metric(daily_ics)

    crowding = _crowding_metric(factor_name, factor_panel, peer_factors)
    if crowding is not None:
        metrics["crowding"] = crowding

    beta_neutral = _beta_neutral_metric(factor, market_returns)
    if beta_neutral is not None:
        metrics["beta_neutral"] = beta_neutral

    metrics["tail_risk"] = _tail_risk_metric(daily_ics)

    return metrics


def _score_icir(value: float, config: ScorecardConfig) -> DimensionScore:
    th = config.thresholds["icir"]
    if value >= th["strong"]:
        quality = ScorecardQuality.STRONG
    elif value >= th["watch"]:
        quality = ScorecardQuality.WATCH
    elif value >= th["weak"]:
        quality = ScorecardQuality.WEAK
    else:
        quality = ScorecardQuality.INVALID

    # 归一化分数范围为 0 到 100。
    if value >= th["strong"]:
        norm: float = 100.0
    elif value >= th["watch"]:
        norm = 70.0 + 30.0 * (value - th["watch"]) / (th["strong"] - th["watch"])
    elif value >= th["weak"]:
        norm = 40.0 + 30.0 * (value - th["weak"]) / (th["watch"] - th["weak"])
    else:
        norm = 10.0 + 30.0 * value / th["weak"]

    return DimensionScore(
        dimension="icir",
        raw_value=value,
        normalized_score=min(100.0, max(0.0, norm)),
        quality=quality,
        weight=config.weights.get("icir", 0.25),
        details={"thresholds": th},
    )


def _score_stability(value: float, config: ScorecardConfig) -> DimensionScore:
    th = config.thresholds["stability"]
    if value >= th["strong"]:
        quality = ScorecardQuality.STRONG
    elif value >= th["watch"]:
        quality = ScorecardQuality.WATCH
    elif value >= th["weak"]:
        quality = ScorecardQuality.WEAK
    else:
        quality = ScorecardQuality.INVALID

    norm = min(100.0, max(0.0, value * 100.0))

    return DimensionScore(
        dimension="stability",
        raw_value=value,
        normalized_score=norm,
        quality=quality,
        weight=config.weights.get("stability", 0.20),
    )


def _score_turnover(value: float, config: ScorecardConfig) -> DimensionScore:
    th = config.thresholds["turnover"]
    # 换手率越低越好
    if value <= th["strong"]:
        quality = ScorecardQuality.STRONG
    elif value <= th["watch"]:
        quality = ScorecardQuality.WATCH
    elif value <= th["weak"]:
        quality = ScorecardQuality.WEAK
    else:
        quality = ScorecardQuality.INVALID

    # 反向归一化
    if value <= th["strong"]:
        norm = 100.0
    elif value <= th["watch"]:
        norm = 70.0 + 30.0 * (th["watch"] - value) / (th["watch"] - th["strong"])
    elif value <= th["weak"]:
        norm = 40.0 + 30.0 * (th["weak"] - value) / (th["weak"] - th["watch"])
    else:
        norm = 10.0 + 30.0 * (1.0 - value) if value < 1.0 else 10.0

    return DimensionScore(
        dimension="turnover",
        raw_value=value,
        normalized_score=min(100.0, max(0.0, norm)),
        quality=quality,
        weight=config.weights.get("turnover", 0.15),
    )


def _score_decay(value: float, config: ScorecardConfig) -> DimensionScore:
    th = config.thresholds["decay"]
    if value >= th["strong"]:
        quality = ScorecardQuality.STRONG
    elif value >= th["watch"]:
        quality = ScorecardQuality.WATCH
    elif value >= th["weak"]:
        quality = ScorecardQuality.WEAK
    else:
        quality = ScorecardQuality.INVALID

    norm = min(100.0, max(0.0, value * 100.0))

    return DimensionScore(
        dimension="decay",
        raw_value=value,
        normalized_score=norm,
        quality=quality,
        weight=config.weights.get("decay", 0.10),
    )


def _score_crowding(value: float, config: ScorecardConfig) -> DimensionScore:
    th = config.thresholds["crowding"]
    # 拥挤度越低越好
    if value <= th["strong"]:
        quality = ScorecardQuality.STRONG
    elif value <= th["watch"]:
        quality = ScorecardQuality.WATCH
    elif value <= th["weak"]:
        quality = ScorecardQuality.WEAK
    else:
        quality = ScorecardQuality.INVALID

    if value <= th["strong"]:
        norm = 100.0
    elif value <= th["watch"]:
        norm = 70.0 + 30.0 * (th["watch"] - value) / (th["watch"] - th["strong"])
    elif value <= th["weak"]:
        norm = 40.0 + 30.0 * (th["weak"] - value) / (th["weak"] - th["watch"])
    else:
        norm = 10.0 + 30.0 * (1.0 - value) if value < 1.0 else 10.0

    return DimensionScore(
        dimension="crowding",
        raw_value=value,
        normalized_score=min(100.0, max(0.0, norm)),
        quality=quality,
        weight=config.weights.get("crowding", 0.10),
    )


def _score_beta_neutral(value: float, config: ScorecardConfig) -> DimensionScore:
    th = config.thresholds["beta_neutral"]
    if value >= th["strong"]:
        quality = ScorecardQuality.STRONG
    elif value >= th["watch"]:
        quality = ScorecardQuality.WATCH
    elif value >= th["weak"]:
        quality = ScorecardQuality.WEAK
    else:
        quality = ScorecardQuality.INVALID

    norm = min(100.0, max(0.0, value * 100.0))

    return DimensionScore(
        dimension="beta_neutral",
        raw_value=value,
        normalized_score=norm,
        quality=quality,
        weight=config.weights.get("beta_neutral", 0.10),
    )


def _score_tail_risk(value: float, config: ScorecardConfig) -> DimensionScore:
    th = config.thresholds["tail_risk"]
    if value >= th["strong"]:
        quality = ScorecardQuality.STRONG
    elif value >= th["watch"]:
        quality = ScorecardQuality.WATCH
    elif value >= th["weak"]:
        quality = ScorecardQuality.WEAK
    else:
        quality = ScorecardQuality.INVALID

    norm = min(100.0, max(0.0, value * 100.0))

    return DimensionScore(
        dimension="tail_risk",
        raw_value=value,
        normalized_score=norm,
        quality=quality,
        weight=config.weights.get("tail_risk", 0.10),
    )


def _generate_diagnosis(
    dimension_scores: list[DimensionScore],
    metrics: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    strengths = []
    weaknesses = []
    recommendations = []

    for d in dimension_scores:
        if d.quality == ScorecardQuality.STRONG:
            strengths.append(f"{d.dimension}: {d.raw_value:.3f} (优秀)")
        elif (
            d.quality == ScorecardQuality.WEAK or d.quality == ScorecardQuality.INVALID
        ):
            weaknesses.append(f"{d.dimension}: {d.raw_value:.3f} (需要改进)")

    # 基于指标生成建议
    if metrics.get("icir", 0) < 1.0:
        recommendations.append("提升 ICIR：尝试增加因子非线性、组合更多基础因子")

    if metrics.get("stability", 0) < 0.5:
        recommendations.append("提升稳定性：增加正则化、使用集成方法、扩大训练窗口")

    if metrics.get("turnover", 1) > 0.5:
        recommendations.append("降低换手率：增加平滑、延长持仓周期、使用交易成本模型")

    if metrics.get("decay", 0) < 0.5:
        recommendations.append("改善衰减：使用长周期特征、增加趋势成分")

    if metrics.get("crowding", 0) > 0.6:
        recommendations.append("降低拥挤度：寻找差异化信号源、正交化处理")

    if metrics.get("beta_neutral", 0) < 0.5:
        recommendations.append("β 中性化：引入市场因子回归残差、使用行业中性化")

    if metrics.get("tail_risk", 0) < 0.4:
        recommendations.append("控制尾部风险：增加下行风险约束、使用 CVaR 优化")

    return strengths, weaknesses, recommendations


__all__ = [
    "ScorecardQuality",
    "ScorecardConfig",
    "DimensionScore",
    "FactorScorecard",
    "generate_factor_scorecard",
]
