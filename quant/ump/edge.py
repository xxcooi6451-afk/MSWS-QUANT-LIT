"""UMP 边裁：单特征阈值规则 + 多规则投票。

对标 abu 的 ``UmpBu.ABuUmpEdge*``（角度/价格/波动/多重）。与主裁不同，
边裁不做聚类，而是从训练样本里**学一条可解释的阈值规则**：某个特征超过
（或低于）阈值时，历史坏交易占比显著偏高，则该区间判为拦截区。

规则可 JSON 持久化，阈值与统计量都可见，便于人工复核。
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from quant.exceptions import ConfigurationError

from .main import UmpDecision

if TYPE_CHECKING:
    from .dataset import TradeSample


@dataclass(frozen=True)
class EdgeVote:
    """单条边裁规则的投票。"""

    name: str
    block: bool
    score: float
    reason: str = ""


@dataclass(frozen=True)
class EdgeRuleConfig:
    """单条规则的搜索配置。"""

    feature: str
    direction: str = "above"      # "above"：特征过大拦截；"below"：特征过小拦截
    target_bad_ratio: float = 0.7  # 候选区间的坏交易占比门槛
    min_support: int = 5           # 候选区间最少样本数

    def __post_init__(self) -> None:
        if self.direction not in ("above", "below"):
            raise ConfigurationError("direction 只能是 'above' 或 'below'")
        if not 0.0 < self.target_bad_ratio <= 1.0:
            raise ConfigurationError("target_bad_ratio 必须落在 (0, 1]")
        if self.min_support < 1:
            raise ConfigurationError("min_support 必须 >= 1")


@dataclass(frozen=True)
class EdgeRule:
    """学好的边裁规则。"""

    name: str
    feature: str
    direction: str
    threshold: float
    bad_ratio: float
    support: int
    weight: float = 1.0

    def applies(self, features: Mapping[str, float]) -> bool:
        return self.feature in features

    def evaluate(self, features: Mapping[str, float]) -> EdgeVote:
        value = float(features.get(self.feature, 0.0))
        hit = value > self.threshold if self.direction == "above" \
            else value < self.threshold
        reason = (
            f"edge:{self.name} {self.feature}={value:.4f} "
            f"{'>' if self.direction == 'above' else '<'} {self.threshold:.4f} "
            f"(历史坏占比 {self.bad_ratio:.2f}, n={self.support})"
        )
        return EdgeVote(name=self.name, block=hit,
                        score=self.bad_ratio if hit else 0.0, reason=reason)

    @classmethod
    def learn(cls, samples: Sequence[TradeSample],
              config: EdgeRuleConfig, *, name: str | None = None,
              weight: float = 1.0) -> EdgeRule | None:
        """在样本上搜索满足门槛的阈值；没有显著区间则返回 None。"""
        usable = [s for s in samples if config.feature in s.features]
        if len(usable) < config.min_support * 2:
            return None
        ordered = sorted(usable, key=lambda s: float(s.features[config.feature]))
        best: EdgeRule | None = None
        best_gain = float("-inf")

        for cut in range(config.min_support, len(ordered) - config.min_support + 1):
            if config.direction == "above":
                candidate = ordered[cut:]
                threshold = float(ordered[cut - 1].features[config.feature])
            else:
                candidate = ordered[:cut]
                threshold = float(ordered[cut].features[config.feature])
            size = len(candidate)
            if size < config.min_support:
                continue
            bad = sum(1 for s in candidate if s.label == 0)
            ratio = bad / size
            if ratio < config.target_bad_ratio:
                continue
            # 目标：坏样本尽可能多、误伤好样本尽可能少
            gain = bad - (size - bad)
            if gain > best_gain:
                best_gain = gain
                best = cls(
                    name=name or f"{config.feature}_{config.direction}",
                    feature=config.feature,
                    direction=config.direction,
                    threshold=round(threshold, 6),
                    bad_ratio=round(ratio, 4),
                    support=size,
                    weight=weight,
                )
        return best


@dataclass(frozen=True)
class EdgeWeightReport:
    """单条规则的命中统计与学到的权重（对标 abu 第 16 节的「按统计赋权」）。"""

    name: str
    hits: int
    correct: int
    precision: float
    coverage: float
    weight: float


def learn_weights(
    samples: Sequence[TradeSample],
    rules: Sequence[EdgeRule],
    *,
    min_hits: int = 3,
    alpha: float = 0.5,
    min_precision: float = 0.5,
) -> tuple[list[EdgeRule], tuple[EdgeWeightReport, ...]]:
    """按每条规则的历史命中精确率给它赋权。

    打分 = 精确率 × 覆盖率^alpha（覆盖率惩罚「偶尔才命中」的规则）；
    精确率低于 ``min_precision`` 或命中数不足 ``min_hits`` 的规则权重为 0
    （仍保留在返回列表里，便于人工复核为什么被弃用）。
    """
    if not samples:
        raise ConfigurationError("learn_weights 需要非空样本")
    if min_hits < 1:
        raise ConfigurationError("min_hits 必须 >= 1")
    if not 0.0 <= alpha <= 1.0:
        raise ConfigurationError("alpha 必须落在 [0, 1]")

    total = len(samples)
    raw: list[tuple[EdgeRule, int, int, float, float, float]] = []
    for rule in rules:
        hits = 0
        correct = 0
        for sample in samples:
            if not rule.applies(sample.features):
                continue
            if rule.evaluate(sample.features).block:
                hits += 1
                if sample.label == 0:
                    correct += 1
        precision = (correct / hits) if hits else 0.0
        coverage = hits / total
        score = (
            precision * (coverage ** alpha)
            if hits >= min_hits and precision >= min_precision else 0.0
        )
        raw.append((rule, hits, correct, precision, coverage, score))

    best = max((item[5] for item in raw), default=0.0)
    weighted: list[EdgeRule] = []
    reports: list[EdgeWeightReport] = []
    for rule, hits, correct, precision, coverage, score in raw:
        weight = (score / best) if best > 0 else 0.0
        weighted.append(EdgeRule(
            name=rule.name, feature=rule.feature, direction=rule.direction,
            threshold=rule.threshold, bad_ratio=rule.bad_ratio,
            support=rule.support, weight=round(weight, 4),
        ))
        reports.append(EdgeWeightReport(
            name=rule.name, hits=hits, correct=correct,
            precision=round(precision, 4), coverage=round(coverage, 4),
            weight=round(weight, 4),
        ))
    return weighted, tuple(reports)


@dataclass
class EdgeJudge:
    """多条边裁规则加权投票。"""

    rules: list[EdgeRule] = field(default_factory=list)
    threshold: float = 0.6        # 加权拦截分达到该值就拦截

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold <= 1.0:
            raise ConfigurationError("EdgeJudge.threshold 必须落在 (0, 1]")

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(sorted({rule.feature for rule in self.rules}))

    @classmethod
    def learn(cls, samples: Sequence[TradeSample],
              configs: Sequence[EdgeRuleConfig], *, threshold: float = 0.6,
              weights: Mapping[str, float] | None = None) -> EdgeJudge:
        rules = []
        for config in configs:
            rule = EdgeRule.learn(
                samples, config,
                weight=(weights or {}).get(config.feature, 1.0),
            )
            if rule is not None:
                rules.append(rule)
        return cls(rules=rules, threshold=threshold)

    @classmethod
    def learn_with_weights(
        cls, samples: Sequence[TradeSample],
        configs: Sequence[EdgeRuleConfig], *, threshold: float = 0.6,
        min_hits: int = 3, alpha: float = 0.5, min_precision: float = 0.5,
    ) -> tuple[EdgeJudge, tuple[EdgeWeightReport, ...]]:
        """先学规则，再**按历史命中精确率自动赋权**（不再手填权重）。"""
        base = cls.learn(samples, configs, threshold=threshold)
        weighted, reports = learn_weights(
            samples, base.rules, min_hits=min_hits, alpha=alpha,
            min_precision=min_precision,
        )
        return cls(rules=weighted, threshold=threshold), reports

    def decide(self, features: Mapping[str, float]) -> UmpDecision:
        applicable = [r for r in self.rules if r.applies(features)]
        if not applicable:
            return UmpDecision(block=False, reason="edge:no_rule")
        votes = [(rule, rule.evaluate(features)) for rule in applicable]
        total_weight = sum(rule.weight for rule, _ in votes)
        score = (
            sum(rule.weight * vote.score for rule, vote in votes) / total_weight
        ) if total_weight else 0.0
        blocking = [vote for _, vote in votes if vote.block]
        if score >= self.threshold and blocking:
            return UmpDecision(
                block=True,
                reason="; ".join(v.reason for v in blocking),
                cluster=-1,
            )
        return UmpDecision(block=False, reason="edge:below_threshold")

    # ── 持久化 ──────────────────────────────────────────────────────────

    def dump(self, path: str | Path) -> Path:
        payload = {
            "version": 1,
            "threshold": self.threshold,
            "rules": [asdict(r) for r in self.rules],
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> EdgeJudge:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ConfigurationError(f"不支持的边裁版本: {payload.get('version')}")
        return cls(
            rules=[EdgeRule(**r) for r in payload["rules"]],
            threshold=float(payload["threshold"]),
        )
