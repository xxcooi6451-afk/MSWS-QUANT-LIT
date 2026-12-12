"""最热概念热度评分（纯函数，零 I/O）。

把"板块资金净流入 + 涨停家数 + 连板高度"合成一个显式、可解释的热度分，
替代只看 ``net_inflow`` 的单指标排序——单看资金流入会把"资金避险流入但没有
涨停效应"的板块排在真热点前面。

评分口径：
  - 每个分量在参与比较的概念集合内做 min-max 归一（全相同则该分量贡献 0）；
  - 归一后按权重加权求和，得分落在 [0, 1]；
  - 权重可配置，默认偏重资金流入与涨停家数。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ConceptHeatWeights:
    """热度分权重（非负，至少一项 > 0；内部会归一）。"""

    net_inflow: float = 0.40
    limit_up_count: float = 0.35
    max_streak: float = 0.25

    def normalized(self) -> dict[str, float]:
        weights = {
            "net_inflow": float(self.net_inflow),
            "limit_up_count": float(self.limit_up_count),
            "max_streak": float(self.max_streak),
        }
        if any(v < 0 for v in weights.values()):
            raise ValueError("热度分权重不能为负")
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("热度分权重之和必须为正")
        return {k: v / total for k, v in weights.items()}


@dataclass(frozen=True)
class ConceptHeatInput:
    """单个概念的原始热度输入。"""

    code: str
    name: str = ""
    net_inflow: float = 0.0
    limit_up_count: int = 0
    max_streak: int = 0


@dataclass(frozen=True)
class HotConcept:
    """排序后的概念热度结果。"""

    rank: int
    code: str
    name: str
    score: float
    net_inflow: float
    limit_up_count: int
    max_streak: int
    components: Mapping[str, float] = field(default_factory=dict)


def _minmax(values: Sequence[float]) -> list[float]:
    """min-max 归一到 [0, 1]；上下界相等时全部记 0（该分量不提供区分度）。"""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        return [0.0] * len(values)
    span = hi - lo
    return [(v - lo) / span for v in values]


def rank_hot_concepts(
    concepts: Iterable[ConceptHeatInput],
    weights: ConceptHeatWeights | None = None,
) -> list[HotConcept]:
    """按热度分从高到低排序概念。

    平局时依次比较：资金流入 > 涨停家数 > 代码（保证结果确定）。
    """
    items = list(concepts)
    if not items:
        return []
    w = (weights or ConceptHeatWeights()).normalized()

    inflow_norm = _minmax([float(c.net_inflow) for c in items])
    limit_norm = _minmax([float(c.limit_up_count) for c in items])
    streak_norm = _minmax([float(c.max_streak) for c in items])

    scored: list[HotConcept] = []
    for i, c in enumerate(items):
        components = {
            "net_inflow": inflow_norm[i],
            "limit_up_count": limit_norm[i],
            "max_streak": streak_norm[i],
        }
        score = sum(w[k] * v for k, v in components.items())
        scored.append(HotConcept(
            rank=0,
            code=str(c.code),
            name=str(c.name),
            score=round(score, 6),
            net_inflow=float(c.net_inflow),
            limit_up_count=int(c.limit_up_count),
            max_streak=int(c.max_streak),
            components=components,
        ))

    scored.sort(
        key=lambda h: (-h.score, -h.net_inflow, -h.limit_up_count, h.code)
    )
    return [
        HotConcept(
            rank=idx, code=h.code, name=h.name, score=h.score,
            net_inflow=h.net_inflow, limit_up_count=h.limit_up_count,
            max_streak=h.max_streak, components=h.components,
        )
        for idx, h in enumerate(scored, start=1)
    ]


__all__ = [
    "ConceptHeatInput",
    "ConceptHeatWeights",
    "HotConcept",
    "rank_hot_concepts",
]
