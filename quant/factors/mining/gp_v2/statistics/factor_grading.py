"""统计层重导出：因子分级实现已统一到 ``gp_v2/evaluation/factor_grading.py``。

2026-11-12 收敛：本文件原为 evaluation 版的并行副本，两者**全部方法体与配置
默认值完全一致**（AST 等价），仅注释/文档字符串不同。此处保留同名符号以满足
``statistics/__init__`` 与既有调用方的导入路径。

详见 docs/audit/GP_DUPLICATION_AUDIT_2026.md §9.1。
"""
from __future__ import annotations

from ..evaluation.factor_grading import (
    FactorGrade,
    FactorGradeConfig,
    FactorGrader,
    FactorGradeResult,
    grade_factor,
)

__all__ = [
    "FactorGrade",
    "FactorGradeConfig",
    "FactorGradeResult",
    "FactorGrader",
    "grade_factor",
]
