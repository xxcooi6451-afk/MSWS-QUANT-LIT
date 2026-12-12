"""GP v2.0 多目标融合评分 + 过拟合惩罚（唯一实现）。

ICIR(0.35) + 稳定性(0.20) + 衰减(0.15) + 换手率(0.10) + 拥挤度(0.20) + 过拟合惩罚

口径说明（2026-11-12）：`gp_v2/statistics/composite_fitness.py` 曾是本文件的
并行副本，两者 AST 仅差文档字符串，默认权重为 0.15/0.15（本文件）vs 0.10/0.20
（statistics）。**两份文件的模块文档都写 0.10/0.20**，故以 0.10/0.20 为口径
统一，statistics 侧改为薄重导出。详见 docs/audit/GP_DUPLICATION_AUDIT_2026.md §9.1。
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .extended_metrics_v2 import ExtendedMetricsV2
from .ic_evaluator_v2 import ICEvaluatorV2
from .purged_cv_integration import PurgedCVIntegration, PurgedCVResult


@dataclass
class CompositeFitnessConfig:
    """多目标融合配置"""
    w_icir: float = 0.35
    w_stability: float = 0.20
    w_decay: float = 0.15
    w_turnover: float = 0.10
    w_crowding: float = 0.20
    overfitting_penalty_weight: float = 0.20
    min_cv_icir: float = 0.1
    max_overfitting_prob: float = 0.5
    rating_thresholds: dict[str, float] = field(default_factory=lambda: {
        'A': 80, 'B': 65, 'C': 50, 'D': 35
    })
    def __post_init__(self):
        total = self.w_icir + self.w_stability + self.w_decay + self.w_turnover + self.w_crowding
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"权重之和必须为 1.0, 得到 {total}")


@dataclass
class CompositeFitnessResult:
    factor_name: str
    icir_score: float
    stability_score: float
    decay_score: float
    turnover_score: float
    crowding_score: float
    overfitting_penalty: float
    composite_score: float
    rating: str
    details: dict[str, Any] = field(default_factory=dict)
    def to_dict(self) -> dict:
        return {
            'factor_name': self.factor_name,
            'icir_score': self.icir_score,
            'stability_score': self.stability_score,
            'decay_score': self.decay_score,
            'turnover_score': self.turnover_score,
            'crowding_score': self.crowding_score,
            'overfitting_penalty': self.overfitting_penalty,
            'composite_score': self.composite_score,
            'rating': self.rating,
            'details': self.details,
        }


class CompositeFitnessEvaluator:
    def __init__(self, config: CompositeFitnessConfig | None = None):
        self.config = config or CompositeFitnessConfig()
        self.ic_evaluator = ICEvaluatorV2()
        self.extended_metrics = ExtendedMetricsV2()
        self.purged_cv = PurgedCVIntegration()
    def set_data(self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame):
        self.ic_evaluator.set_data(factor_panel, returns_panel)
        self.extended_metrics.set_data(factor_panel, returns_panel)
        self.purged_cv.set_data(factor_panel, returns_panel)
    def evaluate(self, factor_values: np.ndarray, factor_name: str = "factor", peer_factors: list[np.ndarray] | None = None, run_cv: bool = True) -> CompositeFitnessResult:
        ic_report = self.ic_evaluator.evaluate_factor(factor_values, factor_name)
        scorecard = self.extended_metrics.generate_scorecard(factor_values, factor_name=factor_name, peer_factors=peer_factors)
        cv_result = None
        overfitting_penalty = 0.0
        if run_cv:
            cv_result = self.purged_cv.run_purged_kfold_cv(factor_values, factor_name)
            overfitting_penalty = self._compute_overfitting_penalty(cv_result)
        icir_score = min(abs(ic_report.icir) / 0.5, 1.0) * 100
        stability_score = scorecard.stability_score
        decay_score = scorecard.decay_score
        turnover_score = scorecard.turnover_score
        crowding_score = scorecard.crowding_score
        base_score = (self.config.w_icir * icir_score + self.config.w_stability * stability_score + self.config.w_decay * decay_score + self.config.w_turnover * turnover_score + self.config.w_crowding * crowding_score)
        composite_score = base_score * (1 - self.config.overfitting_penalty_weight * overfitting_penalty)
        composite_score = max(0, min(100, composite_score))
        rating = self._get_rating(composite_score)
        return CompositeFitnessResult(factor_name=factor_name, icir_score=icir_score, stability_score=stability_score, decay_score=decay_score, turnover_score=turnover_score, crowding_score=crowding_score, overfitting_penalty=overfitting_penalty, composite_score=composite_score, rating=rating, details={'ic_report': ic_report.to_dict() if hasattr(ic_report, 'to_dict') else {}, 'scorecard': scorecard.to_dict(), 'cv_result': cv_result.to_dict() if cv_result else {}, 'weights': {'icir': self.config.w_icir, 'stability': self.config.w_stability, 'decay': self.config.w_decay, 'turnover': self.config.w_turnover, 'crowding': self.config.w_crowding}})
    def _compute_overfitting_penalty(self, cv_result: PurgedCVResult) -> float:
        penalty = 0.0
        if cv_result.cv_icir_mean < self.config.min_cv_icir:
            penalty += 0.3
        penalty += cv_result.overfitting_probability * 0.4
        if cv_result.deflated_sharpe < 1.0:
            penalty += 0.3
        return min(1.0, penalty)
    def _get_rating(self, score: float) -> str:
        for rating, threshold in sorted(self.config.rating_thresholds.items(), key=lambda x: -x[1]):
            if score >= threshold:
                return rating
        return 'F'
    def batch_evaluate(self, factor_exprs: list[str], factor_funcs: list[Callable], params_list: list[dict] | None = None, run_cv: bool = True) -> dict[str, CompositeFitnessResult]:
        results = {}
        for expr, func, params in zip(factor_exprs, factor_funcs, params_list or [{}] * len(factor_exprs), strict=False):
            try:
                factor_values = func(self.ic_evaluator._factor_panel, **params)
                if factor_values.shape != self.ic_evaluator._factor_values.shape:
                    factor_values = factor_values.reshape(self.ic_evaluator._factor_values.shape)
                results[expr] = self.evaluate(factor_values, expr, run_cv=run_cv)
            except Exception as e:
                results[expr] = CompositeFitnessResult(factor_name=expr, icir_score=0, stability_score=0, decay_score=0, turnover_score=0, crowding_score=0, overfitting_penalty=1.0, composite_score=0, rating='F', details={'error': str(e)})
        return results


def compute_composite_fitness(factor_panel: pd.DataFrame, returns_panel: pd.DataFrame, factor_func: Callable, factor_name: str = "factor", config: CompositeFitnessConfig | None = None, **params) -> CompositeFitnessResult:
    evaluator = CompositeFitnessEvaluator(config)
    evaluator.set_data(factor_panel, returns_panel)
    factor_values = factor_func(factor_panel, **params)
    return evaluator.evaluate(factor_values, factor_name)


__all__ = [
    "CompositeFitnessConfig",
    "CompositeFitnessResult",
    "CompositeFitnessEvaluator",
    "compute_composite_fitness",
]
