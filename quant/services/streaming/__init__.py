# streaming/__init__.py - 流式因子引擎包统一导出
from __future__ import annotations

from .alignment import (
    AlignmentConfig,
    AlignmentManager,
    StreamAligner,
    TemporalJoinManager,
    WatermarkConfig,
    WatermarkManager,
    WatermarkStrategy,
)
from .core import (
    AggregationType,
    FactorState,
    IncrementalOperator,
    InMemoryStateBackend,
    StateBackend,
    TieredStateBackend,
    WindowSpec,
    WindowType,
)
from .engine import (
    ProcessingMode,
    StreamFactor,
    StreamingConfig,
    StreamingFactorEngine,
    create_streaming_engine,
)
from .operators import (
    INCREMENTAL_OPERATORS,
    CompositeIncrementalOperator,
    RollingCountOperator,
    RollingMeanOperator,
    RollingMinMaxOperator,
    RollingStdOperator,
    RollingSumOperator,
    get_incremental_operator,
)

__all__ = [
    # 核心类型
    "WindowType", "AggregationType", "WindowSpec", "FactorState",
    "IncrementalOperator", "StateBackend", "InMemoryStateBackend",
    "TieredStateBackend",
    # 增量算子
    "RollingMeanOperator", "RollingStdOperator", "RollingMinMaxOperator",
    "RollingSumOperator", "RollingCountOperator",
    "INCREMENTAL_OPERATORS", "get_incremental_operator",
    "CompositeIncrementalOperator",
    # 水印/对齐
    "WatermarkStrategy", "WatermarkConfig", "WatermarkManager",
    "AlignmentConfig", "AlignmentManager", "TemporalJoinManager",
    "StreamAligner",
    # 引擎
    "ProcessingMode", "StreamingConfig", "StreamFactor", "StreamingFactorEngine",
    "create_streaming_engine",
]

# 条件导出必须在 __all__ 初始化之后追加，且不能再重新赋值。
try:
    from .core import RedisStateBackend
    __all__ += ["RedisStateBackend"]
except ImportError:
    pass

try:
    from .core import RocksDBStateBackend
    __all__ += ["RocksDBStateBackend"]
except ImportError:
    pass
