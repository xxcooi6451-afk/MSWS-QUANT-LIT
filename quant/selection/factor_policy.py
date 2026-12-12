"""从因子分级 + 稳定性/敏感性结果生成可执行的多因子策略蓝图。

闭环链路::

    FactorGradeResult + StabilityRobustnessResult
        -> 进池门禁（等级 / 参数敏感性 / 过拟合概率 / ICIR）
        -> 权重（ICIR 打底，敏感性与过拟合惩罚）
        -> 持有与退出规则（按 IC 半衰期定调仓频率；因子降级即出池）
        -> strategy_config（可直接喂给 MultiFactorConfig / 回测）

设计要点：
  - 纯函数、零 I/O：输入是已经算好的分级与稳定性结果，本模块不重新评估；
  - 每个因子都会产出一条带理由的决策（included / excluded），便于验收与审计；
  - 输出用 ``ic_weighted`` 加权方案 + ``ic_values`` 承载权重，复用既有打分器。
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# 等级强弱顺序（用于进池门槛比较）
_GRADE_ORDER: dict[str, int] = {
    "USELESS": 0,
    "MARGINAL": 1,
    "VALID": 2,
    "STRONG": 3,
}
_GRADE_NAME: dict[int, str] = {v: k for k, v in _GRADE_ORDER.items()}


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def grade_rank(grade: str) -> int:
    """把等级字符串映射为可比较的序号；未知等级按 USELESS 处理。"""
    return _GRADE_ORDER.get(str(grade).upper(), 0)


def grade_name(rank: int) -> str:
    """序号 → 等级名（用于生成可读理由）。"""
    return _GRADE_NAME.get(int(rank), "USELESS")


@dataclass(frozen=True)
class FactorCandidate:
    """单个因子的分级 + 敏感性摘要（策略生成的输入单元）。

    ``sensitivity`` / ``overfitting_prob`` 约定：0 = 无已知惩罚（稳健），
    1 = 最差。默认 0 表示"调用方未提供惩罚信息"；保守口径（如 Purged CV
    失败时记 1.0）由 ``FactorGrader`` 负责给出，本模块不替调用方假设风险。
    """

    name: str
    grade: str = "MARGINAL"
    icir: float = 0.0
    cv_icir: float = 0.0
    overfitting_prob: float = 0.0
    composite_score: float = 0.0
    sensitivity: float = 0.0        # 0=稳健, 1=极敏感
    ic_half_life: float = 0.0
    stability_score: float = 0.0
    warnings: tuple[str, ...] = ()

    @classmethod
    def from_results(
        cls,
        grade_result: Any,
        stability_result: Any | None = None,
    ) -> FactorCandidate:
        """从 FactorGradeResult（+ 可选 StabilityRobustnessResult）构造候选。

        用鸭子类型取值，避免把本模块绑死在挖掘子包的具体类上。
        """
        grade = getattr(grade_result, "grade", "MARGINAL")
        grade_value = getattr(grade, "value", grade)

        sensitivity = 0.0
        half_life = 0.0
        stability_score = 0.0
        warnings: tuple[str, ...] = ()
        if stability_result is not None:
            params = getattr(stability_result, "param_sensitivity", None) or []
            if params:
                sensitivity = max(
                    float(getattr(p, "sensitivity_score", 0.0)) for p in params
                )
            ic_stability = getattr(stability_result, "ic_stability", None)
            half_life = float(getattr(ic_stability, "ic_half_life", 0.0) or 0.0)
            stability_score = float(
                getattr(stability_result, "overall_stability_score", 0.0) or 0.0
            )
            warnings = tuple(
                str(w) for w in (getattr(stability_result, "warnings", None) or [])
            )

        reasons = getattr(grade_result, "reasons", None) or []
        return cls(
            name=str(getattr(grade_result, "factor_name", "")
                     or getattr(stability_result, "factor_name", "")),
            grade=grade_name(grade_rank(str(grade_value))),
            icir=float(getattr(grade_result, "icir", 0.0) or 0.0),
            cv_icir=float(getattr(grade_result, "cv_icir", 0.0) or 0.0),
            overfitting_prob=float(
                getattr(grade_result, "overfitting_prob", 0.0) or 0.0
            ),
            composite_score=float(
                getattr(grade_result, "composite_score", 0.0) or 0.0
            ),
            sensitivity=sensitivity,
            ic_half_life=half_life,
            stability_score=stability_score,
            warnings=warnings + tuple(str(r) for r in reasons[:1]),
        )


@dataclass(frozen=True)
class FactorPolicyConfig:
    """策略生成的准入与权重口径。"""

    min_grade: str = "VALID"          # 进池门槛：至少达到该等级
    min_icir: float = 0.05
    max_sensitivity: float = 0.6      # 参数敏感性上限（越高越不稳）
    max_overfitting_prob: float = 0.5
    max_factors: int = 20             # 进池因子数上限（按权重取前 N）
    top_n: int = 30                   # 组合持仓数（透传）
    default_rebalance_freq: str = "M"
    holding_multiplier: float = 2.0   # 最长持有 ≈ 半衰期 × 该系数

    def __post_init__(self) -> None:
        if grade_rank(self.min_grade) == 0 and self.min_grade.upper() != "USELESS":
            raise ValueError(f"未知的 min_grade: {self.min_grade!r}")
        if self.max_factors < 1:
            raise ValueError("max_factors 必须 >= 1")
        if self.top_n < 1:
            raise ValueError("top_n 必须 >= 1")
        if not 0.0 <= self.max_sensitivity <= 1.0:
            raise ValueError("max_sensitivity 必须在 [0, 1]")
        if not 0.0 <= self.max_overfitting_prob <= 1.0:
            raise ValueError("max_overfitting_prob 必须在 [0, 1]")


@dataclass(frozen=True)
class FactorDecision:
    """单个因子的进池决策（含理由，供验收/审计）。"""

    name: str
    included: bool
    weight: float
    reason: str


@dataclass(frozen=True)
class StrategyBlueprint:
    """可直接驱动多因子策略的蓝图。"""

    factor_ids: list[str]
    weights: dict[str, float]
    rebalance_freq: str
    top_n: int
    drop_below_grade: str
    holding_bars: int | None
    decisions: list[FactorDecision] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def strategy_config(
        self, *, allow_empty: bool = False, **overrides: Any
    ) -> dict[str, Any]:
        """转换成 ``MultiFactorConfig`` 可用的关键字参数。

        权重走 ``ic_weighted`` + ``ic_values``，复用既有 IC 加权打分器；
        调用方可用 ``overrides`` 覆盖任意键（如 cash / max_weight）。

        因子池为空时默认**直接报错**：下游 ``StockSelector`` 会把空 factor_ids
        当作"使用全部因子"，那样等于门禁被静默绕过。确需空池请传
        ``allow_empty=True``。
        """
        config: dict[str, Any] = {
            "factor_ids": list(self.factor_ids),
            "weight_method": "ic_weighted",
            "ic_values": dict(self.weights),
            "rebalance_freq": self.rebalance_freq,
            "top_n": self.top_n,
        }
        config.update(overrides)
        if not config.get("factor_ids") and not allow_empty:
            raise ValueError(
                "蓝图没有因子通过门禁，拒绝生成策略配置；"
                "下游会把空 factor_ids 当作使用全部因子，等于绕过门禁。"
                "确需空池请显式传 allow_empty=True。"
            )
        return config

    def summary(self) -> dict[str, Any]:
        """机器可读的验收摘要。"""
        return {
            "n_included": len(self.factor_ids),
            "n_excluded": sum(1 for d in self.decisions if not d.included),
            "factor_ids": list(self.factor_ids),
            "weights": dict(self.weights),
            "rebalance_freq": self.rebalance_freq,
            "holding_bars": self.holding_bars,
            "drop_below_grade": self.drop_below_grade,
            "warnings": list(self.warnings),
        }


def _rebalance_from_half_life(half_lives: Sequence[float], default: str) -> str:
    """按 IC 半衰期中位数挑调仓频率（半衰期越长，调仓越稀疏）。"""
    usable = sorted(h for h in half_lives if h > 0)
    if not usable:
        return default
    mid = usable[len(usable) // 2]
    if mid <= 5:
        return "W"
    if mid <= 20:
        return "M"
    return "Q"


def _raw_weight(candidate: FactorCandidate) -> float:
    """权重打底：ICIR 越大越高，敏感性与过拟合按比例打折。"""
    base = max(float(candidate.icir), 0.0)
    return base * (1.0 - _clip01(candidate.sensitivity)) * (
        1.0 - _clip01(candidate.overfitting_prob)
    )


def _exclusion_reason(
    candidate: FactorCandidate, policy: FactorPolicyConfig, min_rank: int
) -> str | None:
    """返回拒绝理由；通过全部门禁返回 None。"""
    if grade_rank(candidate.grade) < min_rank:
        return f"等级 {candidate.grade} 低于门槛 {policy.min_grade}"
    if candidate.sensitivity > policy.max_sensitivity:
        return (f"参数敏感性 {candidate.sensitivity:.2f} > "
                f"{policy.max_sensitivity:.2f}")
    if candidate.overfitting_prob > policy.max_overfitting_prob:
        return (f"过拟合概率 {candidate.overfitting_prob:.2f} > "
                f"{policy.max_overfitting_prob:.2f}")
    if candidate.icir < policy.min_icir:
        return f"ICIR {candidate.icir:.3f} < {policy.min_icir:.3f}"
    return None


def _allocate_weights(
    included: Sequence[FactorCandidate], max_factors: int
) -> tuple[list[FactorCandidate], dict[str, float]]:
    """权重分配 + 取前 N：返回 (入选因子, 归一化权重)。"""
    raws = {c.name: _raw_weight(c) for c in included}
    total = sum(raws.values())
    if included and total <= 0:
        # ICIR 全为 0 但已通过门禁：退化为等权，避免产出空权重
        raws = dict.fromkeys(raws, 1.0)
        total = float(len(raws))
    ranked = sorted(
        included, key=lambda c: (-raws[c.name], -c.icir, c.name)
    )[:max_factors]
    weights = (
        {c.name: raws[c.name] / total for c in ranked} if total > 0 else {}
    )
    return ranked, weights


def build_strategy_blueprint(
    candidates: Iterable[FactorCandidate],
    config: FactorPolicyConfig | None = None,
) -> StrategyBlueprint:
    """把因子候选转成策略蓝图（进池 / 权重 / 退出规则）。"""
    policy = config or FactorPolicyConfig()
    min_rank = grade_rank(policy.min_grade)

    decisions: list[FactorDecision] = []
    included: list[FactorCandidate] = []
    for cand in candidates:
        if not cand.name:
            continue
        reason = _exclusion_reason(cand, policy, min_rank)
        if reason is not None:
            decisions.append(FactorDecision(cand.name, False, 0.0, reason))
            continue
        included.append(cand)

    ranked, weights = _allocate_weights(included, policy.max_factors)
    kept_names = {c.name for c in ranked}
    for cand in included:
        if cand.name not in kept_names:
            decisions.append(FactorDecision(
                cand.name, False, 0.0,
                f"权重排名超出 max_factors={policy.max_factors}"))
            continue
        decisions.append(FactorDecision(
            cand.name, True, round(weights[cand.name], 6),
            f"等级 {cand.grade}，ICIR={cand.icir:.3f}，"
            f"敏感性={cand.sensitivity:.2f}"))

    factor_ids = [c.name for c in ranked]

    half_lives = [c.ic_half_life for c in ranked]
    rebalance = _rebalance_from_half_life(
        half_lives, policy.default_rebalance_freq)
    usable_hl = [h for h in half_lives if h > 0]
    holding_bars = (
        int(math.ceil(max(usable_hl) * policy.holding_multiplier))
        if usable_hl else None
    )

    warnings: list[str] = []
    if not factor_ids:
        warnings.append("没有因子通过门禁：请放宽 min_grade/min_icir 或补充候选因子")
    for cand in ranked:
        warnings.extend(f"{cand.name}: {w}" for w in cand.warnings)

    decisions.sort(key=lambda d: (not d.included, -d.weight, d.name))
    return StrategyBlueprint(
        factor_ids=factor_ids,
        weights=weights,
        rebalance_freq=rebalance,
        top_n=policy.top_n,
        drop_below_grade=policy.min_grade,
        holding_bars=holding_bars,
        decisions=decisions,
        warnings=warnings,
    )


def blueprint_from_results(
    grade_results: Mapping[str, Any],
    stability_results: Mapping[str, Any] | None = None,
    config: FactorPolicyConfig | None = None,
) -> StrategyBlueprint:
    """便捷入口：``{name: FactorGradeResult}`` → 蓝图。

    ``stability_results`` 为可选的 ``{name: StabilityRobustnessResult}``。
    """
    stability_results = stability_results or {}
    candidates = [
        FactorCandidate.from_results(grade, stability_results.get(name))
        for name, grade in grade_results.items()
    ]
    return build_strategy_blueprint(candidates, config)


__all__ = [
    "FactorCandidate",
    "FactorDecision",
    "FactorPolicyConfig",
    "StrategyBlueprint",
    "blueprint_from_results",
    "build_strategy_blueprint",
    "grade_name",
    "grade_rank",
]
