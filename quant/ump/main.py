"""UMP 主裁：从历史交易结果学习「哪些交易该被拦截」。

对标 abu ``AbuUmpMainBase``：先对训练样本做无监督聚类（GMM），再按每个
簇的**坏交易占比**筛选出「拦截簇」；实盘/回测中对新信号做簇归属判定。

持久化为 JSON（不引入 pickle），推导过程与结论都可人工审阅。
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quant.exceptions import ConfigurationError

from .features import FeatureConfig

if TYPE_CHECKING:
    from .dataset import TradeSample


@dataclass(frozen=True)
class UmpConfig:
    """主裁配置。"""

    n_components: int = 4
    bad_ratio_threshold: float = 0.6
    min_cluster_size: int = 5
    random_state: int = 0
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)

    def __post_init__(self) -> None:
        if self.n_components < 1:
            raise ConfigurationError("n_components 必须 >= 1")
        if not 0.0 <= self.bad_ratio_threshold <= 1.0:
            raise ConfigurationError("bad_ratio_threshold 必须落在 [0, 1]")
        if self.min_cluster_size < 1:
            raise ConfigurationError("min_cluster_size 必须 >= 1")


@dataclass(frozen=True)
class UmpDecision:
    """单笔交易的裁决结果。"""

    block: bool
    reason: str = ""
    cluster: int = -1


@dataclass(frozen=True)
class ClusterStat:
    """单个簇的统计（用于解释裁判为什么拦）。"""

    cluster: int
    size: int
    bad_count: int
    bad_ratio: float
    blocked: bool


@dataclass(frozen=True)
class UmpFitReport:
    """训练产出：簇统计与整体样本情况。"""

    n_samples: int
    n_bad: int
    clusters: tuple[ClusterStat, ...]
    feature_names: tuple[str, ...]

    @property
    def blocked_clusters(self) -> tuple[int, ...]:
        return tuple(c.cluster for c in self.clusters if c.blocked)


class UmpMain:
    """主裁模型：fit → decide，可 JSON 持久化。"""

    version = 1

    def __init__(self, config: UmpConfig | None = None):
        self.config = config or UmpConfig()
        self.feature_names: tuple[str, ...] = ()
        self._mean: list[float] = []
        self._scale: list[float] = []
        self._gmm: Any = None
        self._block_clusters: set[int] = set()
        self.report: UmpFitReport | None = None

    # ── 训练 ────────────────────────────────────────────────────────────

    def fit(self, samples: Sequence[TradeSample]) -> UmpFitReport:
        if len(samples) < self.config.n_components:
            raise ConfigurationError(
                f"样本数 {len(samples)} 少于簇数 {self.config.n_components}"
            )
        try:
            from sklearn.mixture import GaussianMixture
        except ImportError as exc:  # pragma: no cover - 环境缺依赖
            raise ConfigurationError(
                "UMP 主裁训练需要 scikit-learn（pip install scikit-learn）"
            ) from exc

        self.feature_names = tuple(sorted(samples[0].features))
        raw = [sample.as_row(self.feature_names) for sample in samples]
        labels = [sample.label for sample in samples]
        matrix = self._standardize_fit(raw)

        gmm = GaussianMixture(
            n_components=min(self.config.n_components, len(samples)),
            covariance_type="full",
            random_state=self.config.random_state,
        )
        assigned = gmm.fit_predict(matrix)
        self._gmm = gmm

        clusters: list[ClusterStat] = []
        self._block_clusters = set()
        for cluster in range(gmm.n_components):
            members = [i for i, c in enumerate(assigned) if c == cluster]
            size = len(members)
            bad = sum(1 for i in members if labels[i] == 0)
            ratio = (bad / size) if size else 0.0
            blocked = (
                size >= self.config.min_cluster_size
                and ratio >= self.config.bad_ratio_threshold
            )
            if blocked:
                self._block_clusters.add(cluster)
            clusters.append(ClusterStat(cluster, size, bad, round(ratio, 4), blocked))

        self.report = UmpFitReport(
            n_samples=len(samples),
            n_bad=sum(1 for label in labels if label == 0),
            clusters=tuple(clusters),
            feature_names=self.feature_names,
        )
        return self.report

    # ── 裁决 ────────────────────────────────────────────────────────────

    def decide(self, features: Mapping[str, float]) -> UmpDecision:
        if self._gmm is None:
            raise ConfigurationError("主裁尚未训练或加载，无法裁决")
        row = [
            float(features.get(name, 0.0)) for name in self.feature_names
        ]
        matrix = self._standardize_apply([row])
        cluster = int(self._gmm.predict(matrix)[0])
        if cluster in self._block_clusters:
            stat = next(
                (c for c in (self.report.clusters if self.report else ())
                 if c.cluster == cluster),
                None,
            )
            detail = (
                f" bad_ratio={stat.bad_ratio}" if stat is not None else ""
            )
            return UmpDecision(
                block=True,
                reason=f"ump_main:cluster{cluster}{detail}",
                cluster=cluster,
            )
        return UmpDecision(block=False, cluster=cluster)

    # ── 标准化 ──────────────────────────────────────────────────────────

    def _standardize_fit(self, rows: list[list[float]]) -> list[list[float]]:
        n_features = len(self.feature_names)
        cols = list(zip(*rows, strict=False))
        self._mean = [sum(col) / len(col) for col in cols]
        self._scale = []
        for col, mean in zip(cols, self._mean, strict=False):
            var = sum((v - mean) ** 2 for v in col) / len(col)
            std = math.sqrt(var)
            self._scale.append(std if std > 1e-12 else 1.0)
        assert len(self._mean) == n_features
        return self._standardize_apply(rows)

    def _standardize_apply(self, rows: list[list[float]]) -> list[list[float]]:
        out = []
        for row in rows:
            cleaned = []
            for i, value in enumerate(row):
                if value is None or (isinstance(value, float) and math.isnan(value)):
                    value = self._mean[i]
                cleaned.append((float(value) - self._mean[i]) / self._scale[i])
            out.append(cleaned)
        return out

    # ── 持久化（JSON，无 pickle） ────────────────────────────────────────

    def dump(self, path: str | Path) -> Path:
        if self._gmm is None:
            raise ConfigurationError("主裁尚未训练，无法保存")
        gmm = self._gmm
        payload = {
            "version": self.version,
            "feature_names": list(self.feature_names),
            "mean": self._mean,
            "scale": self._scale,
            "config": {
                "n_components": self.config.n_components,
                "bad_ratio_threshold": self.config.bad_ratio_threshold,
                "min_cluster_size": self.config.min_cluster_size,
                "random_state": self.config.random_state,
                "feature_config": asdict(self.config.feature_config),
            },
            "gmm": {
                "n_components": int(gmm.n_components),
                "covariance_type": str(gmm.covariance_type),
                "means": gmm.means_.tolist(),
                "covariances": gmm.covariances_.tolist(),
                "weights": gmm.weights_.tolist(),
                "precisions_cholesky": gmm.precisions_cholesky_.tolist(),
            },
            "block_clusters": sorted(self._block_clusters),
            "report": (
                {
                    "n_samples": self.report.n_samples,
                    "n_bad": self.report.n_bad,
                    "clusters": [asdict(c) for c in self.report.clusters],
                } if self.report else None
            ),
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> UmpMain:
        from sklearn.mixture import GaussianMixture

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != cls.version:
            raise ConfigurationError(f"不支持的 UMP 模型版本: {payload.get('version')}")
        cfg_raw = payload["config"]
        feature_raw = cfg_raw.get("feature_config") or {}
        window_fields = {"price_rank_windows", "vol_windows", "ret_windows"}
        feature_config = FeatureConfig(**{
            key: tuple(value) if key in window_fields else value
            for key, value in feature_raw.items()
        })
        model = cls(UmpConfig(
            n_components=cfg_raw["n_components"],
            bad_ratio_threshold=cfg_raw["bad_ratio_threshold"],
            min_cluster_size=cfg_raw["min_cluster_size"],
            random_state=cfg_raw.get("random_state", 0),
            feature_config=feature_config,
        ))
        model.feature_names = tuple(payload["feature_names"])
        model._mean = [float(v) for v in payload["mean"]]
        model._scale = [float(v) for v in payload["scale"]]

        import numpy as np

        gmm_raw = payload["gmm"]
        gmm = GaussianMixture(
            n_components=int(gmm_raw["n_components"]),
            covariance_type=str(gmm_raw["covariance_type"]),
        )
        gmm.means_ = np.array(gmm_raw["means"], dtype=float)
        gmm.covariances_ = np.array(gmm_raw["covariances"], dtype=float)
        gmm.weights_ = np.array(gmm_raw["weights"], dtype=float)
        gmm.precisions_cholesky_ = np.array(
            gmm_raw["precisions_cholesky"], dtype=float
        )
        gmm.converged_ = True
        gmm.n_iter_ = 0
        model._gmm = gmm
        model._block_clusters = {int(c) for c in payload["block_clusters"]}

        report_raw = payload.get("report")
        if report_raw:
            model.report = UmpFitReport(
                n_samples=report_raw["n_samples"],
                n_bad=report_raw["n_bad"],
                clusters=tuple(
                    ClusterStat(**c) for c in report_raw["clusters"]
                ),
                feature_names=model.feature_names,
            )
        return model
