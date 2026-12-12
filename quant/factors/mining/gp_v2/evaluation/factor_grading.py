"""GP v2.0 因子有效性分级

四级分类：强相关 / 有效 / 边际 / 失效
"""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from .composite_fitness import CompositeFitnessEvaluator


class FactorGrade(Enum):
    """因子等级"""
    STRONG = "STRONG"
    VALID = "VALID"
    MARGINAL = "MARGINAL"
    USELESS = "USELESS"


@dataclass
class FactorGradeConfig:
    """分级配置"""
    strong_icir: float = 0.5
    valid_icir: float = 0.2
    marginal_icir: float = 0.1
    min_cv_icir: float = 0.1
    max_overfitting_prob: float = 0.5
    strong_score: float = 80
    valid_score: float = 60
    marginal_score: float = 40


@dataclass
class FactorGradeResult:
    """分级结果"""
    factor_name: str
    grade: FactorGrade
    icir: float
    cv_icir: float
    overfitting_prob: float
    composite_score: float
    rating: str
    reasons: list[str] = field(default_factory=list)
    def to_dict(self) -> dict:
        return {
            'factor_name': self.factor_name,
            'grade': self.grade.value,
            'icir': self.icir,
            'cv_icir': self.cv_icir,
            'overfitting_prob': self.overfitting_prob,
            'composite_score': self.composite_score,
            'rating': self.rating,
            'reasons': self.reasons,
        }


class FactorGrader:
    """因子分级器"""
    def __init__(self, config: FactorGradeConfig | None = None):
        self.config = config or FactorGradeConfig()
        self.evaluator = CompositeFitnessEvaluator()
    def set_data(self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame):
        self.evaluator.set_data(factor_panel, returns_panel)
    def grade(self, factor_values: np.ndarray, factor_name: str = "factor", peer_factors: list[np.ndarray] | None = None) -> FactorGradeResult:
        result = self.evaluator.evaluate(factor_values, factor_name, peer_factors)
        cv_result = None
        with contextlib.suppress(Exception):
            cv_result = self.evaluator.purged_cv.run_purged_kfold_cv(factor_values, factor_name)
        icir = abs(result.details.get('ic_report', {}).get('icir', 0))
        cv_icir = cv_result.cv_icir_mean if cv_result else 0.0
        overfitting_prob = cv_result.overfitting_probability if cv_result else 1.0
        composite_score = result.composite_score
        rating = result.rating
        grade, reasons = self._determine_grade(icir, cv_icir, overfitting_prob, composite_score, rating)
        return FactorGradeResult(factor_name=factor_name, grade=grade, icir=icir, cv_icir=cv_icir, overfitting_prob=overfitting_prob, composite_score=composite_score, rating=rating, reasons=reasons)
    def _determine_grade(self, icir: float, cv_icir: float, overfitting_prob: float, score: float, rating: str) -> tuple[FactorGrade, list[str]]:
        del rating
        reasons = []
        if icir > self.config.strong_icir and cv_icir > 0.2 and overfitting_prob < 0.3 and score > self.config.strong_score:
            reasons.append(f"ICIR={icir:.3f} > {self.config.strong_icir} (强)")
            reasons.append(f"CV ICIR={cv_icir:.3f} > 0.2")
            reasons.append(f"过拟合概率={overfitting_prob:.3f} < 0.3")
            return FactorGrade.STRONG, reasons
        if icir > self.config.valid_icir and cv_icir > self.config.min_cv_icir and overfitting_prob < self.config.max_overfitting_prob and score > self.config.valid_score:
            reasons.append(f"ICIR={icir:.3f} > {self.config.valid_icir} (有效)")
            reasons.append(f"CV ICIR={cv_icir:.3f} > {self.config.min_cv_icir}")
            return FactorGrade.VALID, reasons
        if icir > self.config.marginal_icir or score > self.config.marginal_score:
            reasons.append(f"ICIR={icir:.3f} > {self.config.marginal_icir} (边际)")
            return FactorGrade.MARGINAL, reasons
        reasons.append(f"ICIR={icir:.3f} 过低，CV ICIR={cv_icir:.3f}，评分={score:.1f}")
        return FactorGrade.USELESS, reasons
    def batch_grade(self, factor_exprs: list[str], factor_funcs: list[Callable], params_list: list[dict] | None = None) -> dict[str, FactorGradeResult]:
        results = {}
        for expr, func, params in zip(factor_exprs, factor_funcs, params_list or [{}] * len(factor_exprs), strict=False):
            try:
                factor_values = func(self.evaluator.ic_evaluator._factor_panel, **params)
                if factor_values.shape != self.evaluator.ic_evaluator._factor_values.shape:
                    factor_values = factor_values.reshape(self.evaluator.ic_evaluator._factor_values.shape)
                results[expr] = self.grade(factor_values, expr)
            except Exception as e:
                results[expr] = FactorGradeResult(factor_name=expr, grade=FactorGrade.USELESS, icir=0, cv_icir=0, overfitting_prob=1.0, composite_score=0, rating='F', reasons=[f"Error: {str(e)}"])
        return results
    def grade_summary(self, results: dict[str, FactorGradeResult]) -> pd.DataFrame:
        data = []
        for name, result in results.items():
            data.append({'factor': name, 'grade': result.grade.value, 'icir': result.icir, 'cv_icir': result.cv_icir, 'overfitting_prob': result.overfitting_prob, 'score': result.composite_score, 'rating': result.rating, 'reasons': '; '.join(result.reasons)})
        return pd.DataFrame(data)


def grade_factor(factor_panel: pd.DataFrame, returns_panel: pd.DataFrame, factor_func: Callable, factor_name: str = "factor", config: FactorGradeConfig | None = None, **params) -> FactorGradeResult:
    grader = FactorGrader(config)
    grader.set_data(factor_panel, returns_panel)
    factor_values = factor_func(factor_panel, **params)
    return grader.grade(factor_values, factor_name)


__all__ = [
    "FactorGrade",
    "FactorGradeConfig",
    "FactorGradeResult",
    "FactorGrader",
    "grade_factor",
]
