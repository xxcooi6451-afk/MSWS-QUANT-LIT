"""Factor ranking and filtering service.

Based on ICIR, IC mean, turnover, category for multi-dimensional factor ranking and filtering.
Supports multi-dimensional ranking: performance, stability, cost, risk, composite.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import pandas as pd

    from quant.factors_zoo.evaluation import FactorEvaluation


class RankingDimension(Enum):
    """Ranking dimension."""
    PERFORMANCE = "performance"
    STABILITY = "stability"
    COST = "cost"
    RISK = "risk"
    COMPOSITE = "composite"


@dataclass(frozen=True)
class RankingCriteria:
    """Ranking and filtering criteria."""
    sort_by: Literal["icir", "ic_mean", "name", "performance", "stability", "cost", "risk", "composite"] = "icir"
    top_n: int = 20
    min_ic: float = 0.0
    max_turnover: float = 1.0
    category: str = "all"
    dimension: RankingDimension = RankingDimension.PERFORMANCE

    def __post_init__(self) -> None:
        if self.top_n < 1:
            raise ValueError("top_n must be >= 1")
        if not 0.0 <= self.min_ic <= 1.0:
            raise ValueError("min_ic must be in [0, 1]")
        if not 0.0 <= self.max_turnover <= 1.0:
            raise ValueError("max_turnover must be in [0, 1]")
        if isinstance(self.dimension, str):
            object.__setattr__(self, "dimension", RankingDimension(self.dimension))


@dataclass(frozen=True)
class FactorRankingEntry:
    """Ranking result entry."""
    factor_name: str
    category: str
    ic_mean: float
    ic_std: float
    icir: float
    turnover: float
    score: float

    performance_score: float | None = None
    stability_score: float | None = None
    cost_score: float | None = None
    risk_score: float | None = None
    composite_score: float | None = None

    quantile_long_short: float | None = None
    quantile_monotonicity: float | None = None
    ic_stability: float | None = None
    oos_ic: float | None = None
    capacity_estimate: float | None = None
    crowding_score: float | None = None
    max_drawdown: float | None = None


def _calculate_performance_score(eval_obj: FactorEvaluation) -> float:
    """Calculate performance score (0-100)."""
    icir_score = min(100, max(0, 50 + 50 * eval_obj.icir)) if eval_obj.icir else 0
    ic_mean_score = min(100, max(0, 50 + 100 * eval_obj.ic_mean)) if eval_obj.ic_mean else 0
    positive_ratio_score = eval_obj.ic_positive_ratio * 100 if eval_obj.ic_positive_ratio else 50
    return icir_score * 0.6 + ic_mean_score * 0.3 + positive_ratio_score * 0.1


def _calculate_stability_score(
    ic_stability: float | None,
    oos_ic: float | None,
    subperiod_consistency: float | None,
    regime_stability: dict[str, float] | None,
) -> float:
    """Calculate stability score (0-100)."""
    scores = []
    if ic_stability is not None:
        scores.append(max(0, min(100, 50 + 50 * ic_stability)))
    if oos_ic is not None:
        scores.append(max(0, min(100, 50 + 100 * oos_ic)))
    if subperiod_consistency is not None:
        scores.append(subperiod_consistency * 100)
    if regime_stability:
        regime_scores = [max(0, min(100, 50 + 100 * v)) for v in regime_stability.values() if v is not None]
        if regime_scores:
            scores.append(sum(regime_scores) / len(regime_scores))
    return sum(scores) / len(scores) if scores else 50.0


def _calculate_cost_score(
    turnover: float,
    capacity: float | None,
    transaction_cost_bps: float | None,
    net_return_after_cost: float | None,
) -> float:
    """Calculate cost score (0-100, higher is better)."""
    turnover_score = max(0.0, 100.0 - turnover * 1000.0)
    capacity_score = 50.0
    if capacity is not None:
        if capacity > 1e9:
            capacity_score = 100.0
        elif capacity > 1e8:
            capacity_score = 80.0
        elif capacity > 1e7:
            capacity_score = 60.0
        else:
            capacity_score = 30.0
    cost_bps_score = 50.0
    if transaction_cost_bps is not None:
        cost_bps_score = max(0.0, 100.0 - transaction_cost_bps)
    net_score = 50.0
    if net_return_after_cost is not None:
        net_score = max(0.0, min(100.0, 50.0 + 1000.0 * net_return_after_cost))
    return turnover_score * 0.4 + capacity_score * 0.2 + cost_bps_score * 0.2 + net_score * 0.2


def _calculate_risk_score(
    crowding_score: float | None,
    max_drawdown: float | None,
    var_95: float | None,
) -> float:
    """Calculate risk score (0-100, higher is better = lower risk)."""
    scores = []
    if crowding_score is not None:
        scores.append(max(0, 100 * (1 - crowding_score)))
    if max_drawdown is not None:
        scores.append(max(0, 100 * (1 - max_drawdown)))
    if var_95 is not None:
        scores.append(max(0, 100 * (1 - var_95 * 10)))
    return sum(scores) / len(scores) if scores else 50.0


def rank_factors(
    evaluations: list[tuple[str, str, FactorEvaluation, float]],
    criteria: RankingCriteria | None = None,
    extended_metrics: dict[str, dict[str, Any]] | None = None,
) -> list[FactorRankingEntry]:
    """Rank and filter factors with multi-dimensional support."""
    if criteria is None:
        criteria = RankingCriteria()

    entries = []
    for name, category, eval_obj, turnover in evaluations:
        if criteria.category != "all" and category != criteria.category:
            continue
        if eval_obj.ic_mean < criteria.min_ic:
            continue
        if turnover > criteria.max_turnover:
            continue

        ext = extended_metrics.get(name, {}) if extended_metrics else {}

        perf_score = _calculate_performance_score(eval_obj)

        stab_score = _calculate_stability_score(
            ext.get("stability", {}).get("ic_stability"),
            ext.get("stability", {}).get("out_of_sample_ic"),
            ext.get("stability", {}).get("subperiod_consistency"),
            ext.get("stability", {}).get("regime_stability"),
        )

        cost_score = _calculate_cost_score(
            turnover,
            ext.get("turnover", {}).get("capacity_estimate"),
            ext.get("turnover", {}).get("transaction_cost_bps"),
            ext.get("turnover", {}).get("net_return_after_cost"),
        )

        risk_score = _calculate_risk_score(
            ext.get("crowding", {}).get("crowding_score"),
            ext.get("risk", {}).get("max_drawdown"),
            ext.get("risk", {}).get("var_95"),
        )

        composite = perf_score * 0.3 + stab_score * 0.2 + cost_score * 0.25 + risk_score * 0.25

        base_score = eval_obj.icir * 0.7 + eval_obj.ic_mean * 100 * 0.3 - turnover * 10

        entries.append(FactorRankingEntry(
            factor_name=name,
            category=category,
            ic_mean=eval_obj.ic_mean,
            ic_std=eval_obj.ic_std,
            icir=eval_obj.icir,
            turnover=turnover,
            score=base_score,
            performance_score=perf_score,
            stability_score=stab_score,
            cost_score=cost_score,
            risk_score=risk_score,
            composite_score=composite,
            quantile_long_short=ext.get("quantile", {}).get("long_short_return"),
            quantile_monotonicity=ext.get("quantile", {}).get("monotonicity_score"),
            ic_stability=ext.get("stability", {}).get("ic_stability"),
            oos_ic=ext.get("stability", {}).get("out_of_sample_ic"),
            capacity_estimate=ext.get("turnover", {}).get("capacity_estimate"),
            crowding_score=ext.get("crowding", {}).get("crowding_score"),
            max_drawdown=ext.get("risk", {}).get("max_drawdown"),
        ))

    sort_key = criteria.sort_by
    if sort_key == "performance":
        entries.sort(key=lambda e: e.performance_score or 0, reverse=True)
    elif sort_key == "stability":
        entries.sort(key=lambda e: e.stability_score or 0, reverse=True)
    elif sort_key == "cost":
        entries.sort(key=lambda e: e.cost_score or 0, reverse=True)
    elif sort_key == "risk":
        entries.sort(key=lambda e: e.risk_score or 0, reverse=True)
    elif sort_key == "composite":
        entries.sort(key=lambda e: e.composite_score or 0, reverse=True)
    elif sort_key == "icir":
        entries.sort(key=lambda e: e.icir, reverse=True)
    elif sort_key == "ic_mean":
        entries.sort(key=lambda e: e.ic_mean, reverse=True)
    elif sort_key == "name":
        entries.sort(key=lambda e: e.factor_name)
    else:
        entries.sort(key=lambda e: e.score, reverse=True)

    return entries[:criteria.top_n]


def evaluate_factor_batch(
    factor_panels: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    categories: dict[str, str] | None = None,
) -> list[tuple[str, str, FactorEvaluation, float]]:
    """批量评估多个因子。"""
    import pandas as pd

    from quant.factors_zoo.evaluation import (
        FactorEvaluation,
        evaluate_factor_comprehensive,
    )
    from quant.factors_zoo.evaluation.autocorrelation import compute_turnover_analysis

    results = []
    for name, panel in factor_panels.items():
        if not isinstance(panel, pd.DataFrame):
            continue

        turnover_result = compute_turnover_analysis(panel)
        turnover = turnover_result.get("mean_turnover", 0.0)

        ic_analysis = evaluate_factor_comprehensive(
            panel,
            forward_returns,
            factor_name=name,
        )

        best_result = max(ic_analysis.results, key=lambda r: abs(r.icir)) if ic_analysis.results else None
        if best_result:
            eval_obj = FactorEvaluation(
                factor_name=name,
                ic_mean=best_result.ic_mean,
                ic_std=best_result.ic_std,
                icir=best_result.icir,
                ic_positive_ratio=best_result.ic_positive_ratio,
                t_stat=best_result.t_stat,
                p_value=best_result.p_value,
                sample_count=best_result.sample_count,
                confidence_interval_95=best_result.confidence_interval_95,
                information_ratio_annualized=best_result.information_ratio_annualized,
            )
        else:
            eval_obj = FactorEvaluation(
                factor_name=name,
                ic_mean=0.0,
                ic_std=0.0,
                icir=0.0,
                ic_positive_ratio=0.5,
                t_stat=0.0,
                p_value=1.0,
                sample_count=0,
                confidence_interval_95=(0.0, 0.0),
                information_ratio_annualized=0.0,
            )

        category = categories.get(name, "unknown") if categories else "unknown"
        results.append((name, category, eval_obj, turnover))

    return results


def evaluate_factor_batch_extended(
    factor_panels: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    price: pd.DataFrame | None = None,
    peer_factors: dict[str, pd.DataFrame] | None = None,
    categories: dict[str, str] | None = None,
) -> tuple[list[tuple[str, str, FactorEvaluation, float]], dict[str, dict[str, Any]]]:
    """批量评估多个因子（包含扩展指标）。"""
    from quant.factors.mining.extended_metrics import batch_evaluate_factors

    scorecards = batch_evaluate_factors(
        factors=factor_panels,
        forward_returns=forward_returns,
        volume=volume,
        price=price,
        peer_factors=peer_factors,
    )

    evaluations = evaluate_factor_batch(factor_panels, forward_returns, categories)

    extended_metrics = {}
    for sc in scorecards:
        name = sc.factor_name
        extended_metrics[name] = {
            "quantile": {
                "long_short_return": sc.quantile_metrics.long_short_return if sc.quantile_metrics else None,
                "long_short_tstat": sc.quantile_metrics.long_short_tstat if sc.quantile_metrics else None,
                "monotonicity_score": sc.quantile_metrics.monotonicity_score if sc.quantile_metrics else None,
                "quantile_spread": sc.quantile_metrics.quantile_spread if sc.quantile_metrics else None,
            },
            "turnover": {
                "avg_turnover": sc.turnover_metrics.avg_turnover if sc.turnover_metrics else None,
                "turnover_vol": sc.turnover_metrics.turnover_vol if sc.turnover_metrics else None,
                "max_turnover": sc.turnover_metrics.max_turnover if sc.turnover_metrics else None,
                "capacity_estimate": sc.turnover_metrics.capacity_estimate if sc.turnover_metrics else None,
                "liquidity_score": sc.turnover_metrics.liquidity_score if sc.turnover_metrics else None,
                "transaction_cost_bps": sc.turnover_metrics.transaction_cost_bps if sc.turnover_metrics else None,
                "net_return_after_cost": sc.turnover_metrics.net_return_after_cost if sc.turnover_metrics else None,
            },
            "crowding": {
                "similarity_to_peers": sc.crowding_metrics.similarity_to_peers if sc.crowding_metrics else None,
                "max_similarity": sc.crowding_metrics.max_similarity if sc.crowding_metrics else None,
                "crowding_score": sc.crowding_metrics.crowding_score if sc.crowding_metrics else None,
                "overlap_ratio": sc.crowding_metrics.overlap_ratio if sc.crowding_metrics else None,
                "crowded_warning": sc.crowding_metrics.crowded_warning if sc.crowding_metrics else None,
                "peer_factors": sc.crowding_metrics.peer_factors if sc.crowding_metrics else None,
            },
            "stability": {
                "ic_stability": sc.stability_metrics.ic_stability if sc.stability_metrics else None,
                "param_sensitivity": sc.stability_metrics.param_sensitivity if sc.stability_metrics else None,
                "out_of_sample_ic": sc.stability_metrics.out_of_sample_ic if sc.stability_metrics else None,
                "subperiod_consistency": sc.stability_metrics.subperiod_consistency if sc.stability_metrics else None,
                "regime_stability": sc.stability_metrics.regime_stability if sc.stability_metrics else None,
                "robustness_score": sc.stability_metrics.robustness_score if sc.stability_metrics else None,
                "half_life_stability": sc.stability_metrics.half_life_stability if sc.stability_metrics else None,
            },
            "scorecard": sc.to_dict(),
        }

    return evaluations, extended_metrics
