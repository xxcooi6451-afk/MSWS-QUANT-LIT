"""扩展指标 V2 兼容性存根

提供与旧版 extended_metrics_v2 兼容的接口，内部委托给非 V2 实现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class QuantileReturnsV2:
    """分位收益 V2 兼容"""

    factor_name: str
    n_quantiles: int
    forward_period: int
    quantile_stats: list[Any]
    ls_return: float
    ls_sharpe: float
    ls_t_stat: float
    ls_p_value: float
    monotonicity: float
    monotonicity_p: float
    quantile_spread: dict[str, float]
    decay_half_life: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "n_quantiles": self.n_quantiles,
            "forward_period": self.forward_period,
            "quantile_stats": [q.__dict__ for q in self.quantile_stats],
            "ls_return": self.ls_return,
            "ls_sharpe": self.ls_sharpe,
            "ls_t_stat": self.ls_t_stat,
            "ls_p_value": self.ls_p_value,
            "monotonicity": self.monotonicity,
            "monotonicity_p": self.monotonicity_p,
            "quantile_spread": self.quantile_spread,
            "decay_half_life": self.decay_half_life,
        }


@dataclass
class TurnoverMetricsV2:
    """换手指标 V2 兼容"""

    factor_name: str
    mean_turnover: float
    turnover_std: float
    turnover_ir: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "mean_turnover": self.mean_turnover,
            "turnover_std": self.turnover_std,
            "turnover_ir": self.turnover_ir,
        }


@dataclass
class CrowdingMetricsV2:
    """拥挤度指标 V2 兼容"""

    factor_name: str
    crowding_score: float
    crowding_ir: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "crowding_score": self.crowding_score,
            "crowding_ir": self.crowding_ir,
        }


@dataclass
class StabilityMetricsV2:
    """稳定性指标 V2 兼容"""

    factor_name: str
    ic_stability: float
    ic_decay_half_life: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "ic_stability": self.ic_stability,
            "ic_decay_half_life": self.ic_decay_half_life,
        }


@dataclass
class FactorScoreCardV2:
    """因子评分卡 V2 兼容"""

    factor_name: str
    icir: float
    stability: float
    turnover: float
    crowding: float
    composite_score: float
    rating: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "icir": self.icir,
            "stability": self.stability,
            "turnover": self.turnover,
            "crowding": self.crowding,
            "composite_score": self.composite_score,
            "rating": self.rating,
        }


class ExtendedMetricsV2:
    """扩展指标 V2 兼容接口"""

    def __init__(self, config=None):
        self.config = config or {}

    def evaluate(
        self, factor_panel, forward_returns, factor_name="factor", crowding_panel=None
    ):
        # 委托给非 V2 实现
        from ..extended_eval.crowding import analyze_crowding_overlap
        from ..extended_eval.tail_metrics import analyze_tail_performance
        from ..extended_eval.tiered_returns import analyze_tiered_returns
        from ..extended_eval.turnover_capacity import analyze_turnover_capacity

        tiered = analyze_tiered_returns(
            factor_panel, forward_returns, factor_name=factor_name
        )
        tail = analyze_tail_performance(
            factor_panel, forward_returns, factor_name=factor_name
        )
        turnover = analyze_turnover_capacity(
            factor_panel, forward_returns, factor_name=factor_name
        )
        crowding = (
            analyze_crowding_overlap(
                factor_panel, crowding_panel, factor_name=factor_name
            )
            if crowding_panel is not None
            else None
        )

        return type(
            "ExtendedMetricsResult",
            (),
            {
                "tiered_returns": tiered,
                "tail_metrics": tail,
                "turnover_capacity": turnover,
                "crowding": crowding,
            },
        )()


def generate_factor_scorecard_v2(
    factor_panel,
    forward_returns,
    factor_name="factor",
    crowding_panel=None,
    config=None,
):
    """生成因子评分卡 V2 兼容接口"""
    del config

    from ..extended_eval.crowding import analyze_crowding_overlap
    from ..extended_eval.tail_metrics import analyze_tail_performance
    from ..extended_eval.tiered_returns import analyze_tiered_returns
    from ..extended_eval.turnover_capacity import analyze_turnover_capacity

    analyze_tiered_returns(factor_panel, forward_returns, factor_name=factor_name)
    analyze_tail_performance(factor_panel, forward_returns, factor_name=factor_name)
    analyze_turnover_capacity(factor_panel, forward_returns, factor_name=factor_name)
    (
        analyze_crowding_overlap(factor_panel, crowding_panel, factor_name=factor_name)
        if crowding_panel is not None
        else None
    )

    return type(
        "FactorScoreCardV2",
        (),
        {
            "factor_name": factor_name,
            "icir": 0.0,
            "stability": 0.0,
            "turnover": 0.0,
            "crowding": 0.0,
            "composite_score": 0.0,
            "rating": "N/A",
            "to_dict": lambda _self: {"factor_name": factor_name, "rating": "N/A"},
        },
    )()
