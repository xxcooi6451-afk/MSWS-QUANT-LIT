"""二级裁判：用一级裁判的「命中向量」再学一层配合方式。

对标 abu 第 16 节第 6 条「让裁判自己学习怎么配合」：一级裁判各自投票时，
单条规则可能都不够准；但**规则之间的组合**（谁和谁同时命中）往往有强区分度。

流程：
  1. 对每个历史样本算出命中向量（每条规则是否触发）
  2. 用「命中向量 → 交易好坏」训练线性分类器（JSON 持久化，可审阅权重）
  3. 实盘/回测时对新的命中向量预测，判定是否拦截
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quant.exceptions import ConfigurationError

from .edge import EdgeRule
from .main import UmpDecision

if TYPE_CHECKING:
    from .dataset import TradeSample


def hit_vector(features: Mapping[str, float], rules: Sequence[EdgeRule]) -> list[float]:
    """每条规则是否触发（1.0/0.0）。"""
    return [
        1.0 if rule.applies(features) and rule.evaluate(features).block else 0.0
        for rule in rules
    ]


def build_hit_vectors(
    samples: Sequence[TradeSample],
    rules: Sequence[EdgeRule],
) -> tuple[list[list[float]], list[int]]:
    """把样本转成 (命中矩阵, 标签)。"""
    matrix = [hit_vector(sample.features, rules) for sample in samples]
    labels = [sample.label for sample in samples]
    return matrix, labels


@dataclass
class MetaJudge:
    """二级裁判：命中向量 → 拦截判定。"""

    rules: list[EdgeRule]
    coefficients: list[float]
    intercept: float
    threshold: float = 0.5

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(sorted({r.feature for r in self.rules}))

    @classmethod
    def fit(
        cls,
        samples: Sequence[TradeSample],
        rules: Sequence[EdgeRule],
        *,
        threshold: float = 0.5,
    ) -> MetaJudge:
        if not rules:
            raise ConfigurationError("MetaJudge 需要至少一条一级规则")
        labels = {sample.label for sample in samples}
        if len(labels) < 2:
            raise ConfigurationError("MetaJudge 训练需要同时包含好交易与坏交易样本")
        try:
            import numpy as np
            from sklearn.linear_model import LogisticRegression
        except ImportError as exc:  # pragma: no cover - 环境缺依赖
            raise ConfigurationError(
                "MetaJudge 需要 scikit-learn（pip install scikit-learn）"
            ) from exc

        matrix, y = build_hit_vectors(samples, rules)
        # 标签定义：1 = 好交易；模型预测「坏交易」的概率高于阈值则拦截
        model = LogisticRegression(max_iter=1000)
        model.fit(np.asarray(matrix, dtype=float), np.asarray(1 - np.asarray(y)))
        return cls(
            rules=list(rules),
            coefficients=[float(c) for c in model.coef_[0]],
            intercept=float(model.intercept_[0]),
            threshold=threshold,
        )

    def bad_probability(self, features: Mapping[str, float]) -> float:
        z = self.intercept + sum(
            coef * value
            for coef, value in zip(
                self.coefficients, hit_vector(features, self.rules), strict=False
            )
        )
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))

    def decide(self, features: Mapping[str, float]) -> UmpDecision:
        probability = self.bad_probability(features)
        if probability >= self.threshold:
            return UmpDecision(
                block=True,
                reason=(
                    f"meta:bad_probability={probability:.3f} "
                    f"hits={int(sum(hit_vector(features, self.rules)))}"
                ),
                cluster=-1,
            )
        return UmpDecision(block=False, reason="meta:below_threshold")

    # ── 持久化（JSON） ──────────────────────────────────────────────────

    def dump(self, path: str | Path) -> Path:
        from dataclasses import asdict

        payload = {
            "version": 1,
            "threshold": self.threshold,
            "coefficients": self.coefficients,
            "intercept": self.intercept,
            "rules": [asdict(rule) for rule in self.rules],
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> MetaJudge:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ConfigurationError(f"不支持的二级裁判版本: {payload.get('version')}")
        return cls(
            rules=[EdgeRule(**row) for row in payload["rules"]],
            coefficients=[float(c) for c in payload["coefficients"]],
            intercept=float(payload["intercept"]),
            threshold=float(payload.get("threshold", 0.5)),
        )


def build_jurisdiction_digest(
    samples: Sequence[TradeSample], rules: Sequence[EdgeRule]
) -> dict[str, Any]:
    """给出一级裁判的命中分布，便于人工判断是否需要二级裁判。"""
    from collections import Counter

    matrix, labels = build_hit_vectors(samples, rules)
    by_pattern: dict[str, dict[str, int]] = {}
    for row, label in zip(matrix, labels, strict=False):
        key = "".join("1" if v else "0" for v in row)
        bucket = by_pattern.setdefault(key, {"bad": 0, "good": 0})
        bucket["bad" if label == 0 else "good"] += 1
    return {
        "rule_names": [rule.name for rule in rules],
        "patterns": by_pattern,
        "hit_counts": dict(
            Counter(
                rule.name
                for row in matrix
                for rule, value in zip(rules, row, strict=False)
                if value
            )
        ),
    }
