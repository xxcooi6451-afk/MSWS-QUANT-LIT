"""UMP 裁判系统：用历史交易结果学习「该不该执行这笔交易」。

对标 abu 的 ``UmpBu``（主裁 / 边裁 / 自定义裁判）。本包只提供**决策层**：
从已完成的回测里提取交易特征与结果，训练裁判，再作为 ``RiskPlugin``
挂到 ``RiskPluginChain`` 上，对新的买入信号做拦截。

红线（来自 abu 官方文档第 16 节）：训练集与测试集必须严格分离，
禁止用同一段回测数据训练后再指导同一段回测。
"""
from __future__ import annotations

from .committee import UmpCommittee
from .dataset import TradeSample, build_feature_table, round_trip_samples
from .edge import (
    EdgeJudge,
    EdgeRule,
    EdgeRuleConfig,
    EdgeVote,
    EdgeWeightReport,
    learn_weights,
)
from .features import FeatureConfig, extract_features
from .hierarchy import (
    MetaJudge,
    build_hit_vectors,
    build_jurisdiction_digest,
    hit_vector,
)
from .main import UmpMain
from .registry import (
    UmpModelRecord,
    UmpModelRegistry,
    artifact_digest,
    build_record,
    describe_model,
    list_registered_models,
    load_default_registry,
)
from .training import UmpValidationReport, split_samples, train_and_validate

__all__ = [
    "EdgeJudge",
    "EdgeRule",
    "EdgeRuleConfig",
    "EdgeVote",
    "EdgeWeightReport",
    "FeatureConfig",
    "MetaJudge",
    "TradeSample",
    "UmpCommittee",
    "UmpMain",
    "UmpModelRecord",
    "UmpModelRegistry",
    "UmpValidationReport",
    "artifact_digest",
    "build_feature_table",
    "build_hit_vectors",
    "build_jurisdiction_digest",
    "build_record",
    "describe_model",
    "extract_features",
    "hit_vector",
    "learn_weights",
    "list_registered_models",
    "load_default_registry",
    "round_trip_samples",
    "split_samples",
    "train_and_validate",
]
