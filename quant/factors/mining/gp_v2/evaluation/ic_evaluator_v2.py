"""IC 评估器 V2 兼容性存根

提供与旧版 ic_evaluator_v2 兼容的接口，内部委托给非 V2 实现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quant.factors.mining.ic_evaluator import evaluate_factor as _evaluate_factor


@dataclass
class ICReportV2:
    """IC 评估报告 V2 兼容接口"""

    factor_name: str
    ic_mean: float
    ic_std: float
    icir: float
    ic_positive_ratio: float
    # V2 扩展字段
    neutral_ic_mean: float = 0.0
    neutral_ic_std: float = 0.0
    neutral_icir: float = 0.0
    neutral_ic_positive_ratio: float = 0.0
    avg_beta: float = 1.0
    beta_stability: float = 0.0
    beta_t_stat: float = 0.0
    beta_p_value: float = 1.0
    residual_ic_mean: float = 0.0
    residual_icir: float = 0.0
    ic_difference: float = 0.0
    ic_diff_t_stat: float = 0.0
    ic_diff_p_value: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "icir": self.icir,
            "ic_positive_ratio": self.ic_positive_ratio,
            "neutral_ic_mean": self.neutral_ic_mean,
            "neutral_ic_std": self.neutral_ic_std,
            "neutral_icir": self.neutral_icir,
            "neutral_ic_positive_ratio": self.neutral_ic_positive_ratio,
            "avg_beta": self.avg_beta,
            "beta_stability": self.beta_stability,
            "beta_t_stat": self.beta_t_stat,
            "beta_p_value": self.beta_p_value,
            "residual_ic_mean": self.residual_ic_mean,
            "residual_icir": self.residual_icir,
            "ic_difference": self.ic_difference,
            "ic_diff_t_stat": self.ic_diff_t_stat,
            "ic_diff_p_value": self.ic_diff_p_value,
        }


class ICEvaluatorV2:
    """IC 评估器 V2 兼容接口"""

    def __init__(self, config=None):
        self.config = config

    def evaluate(self, factor_panel, forward_returns, factor_name="factor"):
        report = _evaluate_factor(factor_panel, forward_returns, factor_name)
        # 转换为 V2 格式
        return ICReportV2(
            factor_name=report.factor_name,
            ic_mean=report.ic_mean,
            ic_std=report.ic_std,
            icir=report.icir,
            ic_positive_ratio=report.ic_positive_ratio,
        )


# 别名，保持向后兼容
def evaluate_factor_v2(factor_panel, forward_returns, factor_name="factor"):
    return ICEvaluatorV2().evaluate(factor_panel, forward_returns, factor_name)
