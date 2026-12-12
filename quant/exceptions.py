"""旧异常入口 —— 兼容 alias。

历史代码通过 `from quant.exceptions import ...` 引用；
V2.1 统一定义移至 quant/common/errors.py，此处仅做 re-export，
保证旧 import 继续工作且为同一个类对象。
"""
from .common.errors import (
    ConfigurationError,
    ContractViolation,
    DataError,
    DataLookAheadError,
    DataQualityError,
    ExecutionError,
    FactorStoreError,
    IntegrityFailure,
    LedgerViolation,
    LookAheadViolation,
    PITViolation,
    QuantError,
    ReproducibilityError,
    SnapshotError,
    SnapshotIntegrityError,
    SurvivorshipViolation,
    UnknownState,
)

__all__ = [
    "QuantError", "DataError", "ExecutionError",
    "DataQualityError", "DataLookAheadError", "LookAheadViolation",
    "ConfigurationError", "PITViolation",
    "SnapshotIntegrityError", "SnapshotError", "SurvivorshipViolation",
    "ReproducibilityError", "ContractViolation", "IntegrityFailure",
    "LedgerViolation", "UnknownState", "FactorStoreError",
]
