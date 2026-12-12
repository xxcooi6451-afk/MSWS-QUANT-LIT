"""统计层重导出：融合评分实现已统一到 ``gp_v2/evaluation/composite_fitness.py``。

2026-11-12 收敛：本文件原为 evaluation 版的并行副本，两者 AST 仅差文档字符串，
默认权重为 0.15/0.15（evaluation 旧值）vs 0.10/0.20（本文件）。由于两份模块文档
都写 0.10/0.20，最终以 **0.10/0.20** 为口径统一到 evaluation 实现，
此处保留同名符号以满足 ``statistics/__init__`` 与既有调用方的导入路径。

详见 docs/audit/GP_DUPLICATION_AUDIT_2026.md §9.1。
"""
from __future__ import annotations

from ..evaluation.composite_fitness import (
    CompositeFitnessConfig,
    CompositeFitnessEvaluator,
    CompositeFitnessResult,
    compute_composite_fitness,
)

__all__ = [
    "CompositeFitnessConfig",
    "CompositeFitnessResult",
    "CompositeFitnessEvaluator",
    "compute_composite_fitness",
]
