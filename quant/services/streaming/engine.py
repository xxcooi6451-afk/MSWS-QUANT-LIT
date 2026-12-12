# streaming/engine.py - 流式因子引擎主入口
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

try:
    import redis

    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

try:
    import rocksdb  # type: ignore[import-not-found]

    ROCKSDB_AVAILABLE = True
except ImportError:
    ROCKSDB_AVAILABLE = False
    rocksdb = None

from ..advanced_mining.expression_tree import ExprNode, parse_expression
from .alignment import (
    AlignmentConfig,
    AlignmentManager,
    WatermarkConfig,
    WatermarkManager,
    WatermarkStrategy,
)
from .core import (
    FactorState,
    InMemoryStateBackend,
    StateBackend,
    TieredStateBackend,
    WindowSpec,
)

if REDIS_AVAILABLE:
    from .core import RedisStateBackend
if ROCKSDB_AVAILABLE:
    from .core import RocksDBStateBackend

if TYPE_CHECKING:
    from .operators import (
        CompositeIncrementalOperator,
    )
    from ..advanced_mining.expression_evaluator import ExpressionEvaluator

logger = logging.getLogger(__name__)


class ProcessingMode(Enum):
    """处理模式"""

    BATCH = "batch"
    STREAMING = "streaming"
    HYBRID = "hybrid"


@dataclass
class StreamingConfig:
    """流式引擎配置"""

    mode: ProcessingMode = ProcessingMode.STREAMING
    watermark_config: dict[str, Any] | None = None
    alignment_config: dict[str, Any] | None = None
    state_backend: str = "memory"
    redis_config: dict[str, Any] | None = None
    rocksdb_path: str | None = None
    hot_threshold: int = 1000
    checkpoint_interval: int = 1000
    max_batch_size: int = 1000
    num_workers: int = 1
    enable_checkpoint: bool = True


@dataclass
class StreamFactor:
    """流式因子定义"""

    name: str
    expression: str
    window_spec: WindowSpec
    description: str = ""
    tags: list[str] = field(default_factory=list)


class StreamingFactorEngine:
    """流式因子计算引擎主类"""

    def __init__(self, config: StreamingConfig | None = None):
        self.config = config or StreamingConfig()
        self._state_backend: StateBackend | None = None
        self._factors: dict[str, StreamFactor] = {}
        self._operators: dict[str, Any] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._watermark_manager: WatermarkManager | None = None
        self._alignment_manager: AlignmentManager | None = None
        self._evaluator: ExpressionEvaluator | None = None
        self._running = False
        self._lock = threading.RLock()
        self._processed_rows = 0
        self._factor_definitions: dict[str, StreamFactor] = {}
        self._factor_expressions: dict[str, str] = {}

        self._init_components()

    def _init_components(self) -> None:
        """初始化组件"""
        # 状态后端
        if self.config.state_backend == "memory":
            self._state_backend = InMemoryStateBackend()
        elif self.config.state_backend == "redis":
            if REDIS_AVAILABLE:
                self._state_backend = RedisStateBackend(
                    **(self.config.redis_config or {})
                )
            else:
                raise RuntimeError("Redis not available")
        elif self.config.state_backend == "rocksdb":
            if ROCKSDB_AVAILABLE:
                self._state_backend = RocksDBStateBackend(
                    self.config.rocksdb_path or "./factor_state_db"
                )
            else:
                raise RuntimeError("RocksDB not available")
        elif self.config.state_backend == "tiered":
            self._state_backend = TieredStateBackend(
                redis_config=self.config.redis_config,
                rocksdb_path=self.config.rocksdb_path,
                hot_threshold=self.config.hot_threshold,
            )
        else:
            self._state_backend = InMemoryStateBackend()

        self._state_backend.initialize()

        # 水印管理器
        wc = self.config.watermark_config or {}
        wc_obj = WatermarkConfig(
            strategy=WatermarkStrategy(wc.get("strategy", "fixed_delay")),
            delay=timedelta(seconds=wc.get("delay", 300)),
            percentile=wc.get("percentile", 0.95),
            allowed_lateness=timedelta(seconds=wc.get("allowed_lateness", 600)),
        )
        self._watermark_manager = WatermarkManager(wc_obj)

        # 对齐管理器
        ac = self.config.alignment_config or {}
        ac_obj = AlignmentConfig(
            time_column=ac.get("time_column", "timestamp"),
            key_columns=ac.get("key_columns", ["symbol"]),
            tolerance=ac.get("tolerance", "1min"),
            fill_method=ac.get("fill_method", "ffill"),
        )
        self._alignment_manager = AlignmentManager(ac_obj)

        # 表达式求值器
        self._evaluator = None

    def register_factor(self, factor: StreamFactor) -> None:
        """注册流式因子"""
        with self._lock:
            self._factor_definitions[factor.name] = factor
            self._factor_expressions[factor.name] = factor.expression

            # 创建组合增量算子
            from .operators import CompositeIncrementalOperator

            self._operators[factor.name] = CompositeIncrementalOperator(
                aggregations=self._extract_aggregations(factor.expression),
                window_spec=factor.window_spec,
            )

            # 初始化状态
            self._states[factor.name] = {}

            logger.info(f"注册流式因子: {factor.name} = {factor.expression}")

    def _extract_aggregations(self, expression: str) -> list[str]:
        """从表达式中提取聚合函数"""
        import re

        pattern = r"ts_(\w+)"
        matches = re.findall(pattern, expression)
        agg_map = {
            "mean": "mean",
            "std": "std",
            "min": "min",
            "max": "max",
            "sum": "sum",
            "count": "count",
            "rank": "rank",
            "zscore": "zscore",
            "delta": "delta",
            "returns": "returns",
            "corr": "corr",
            "cov": "cov",
            "prod": "prod",
            "argmax": "max",
            "argmin": "min",
        }
        aggs = [agg_map[m] for m in matches if m in agg_map]
        if not aggs:
            aggs = ["mean"]
        return list(set(aggs))

    def _parse_expression(self, expression: str) -> ExprNode:
        """解析表达式字符串为 ExprNode"""
        return parse_expression(expression)

    def process_batch(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """批量处理模式"""
        if df.empty:
            return {}

        results = {}

        with self._lock:
            # 水印更新
            if self._watermark_manager and "timestamp" in df.columns:
                max_ts = pd.to_datetime(df["timestamp"]).max()
                watermark = self._watermark_manager.update(max_ts)

                # 过滤迟到数据
                df["_watermark"] = watermark
                df = df[pd.to_datetime(df["timestamp"]) >= watermark].copy()

        # 对齐
        if self._alignment_manager:
            df = self._alignment_manager.add_data(df)

        # 对每个因子增量计算
        for factor_name, factor in self._factor_definitions.items():
            try:
                result = self._process_factor(factor, df)
                if result is not None and not result.empty:
                    results[factor_name] = result
            except Exception:
                logger.exception("因子 %s 计算失败", factor_name)
                results[factor_name] = pd.DataFrame()

        self._processed_rows += len(df)

        # 定期检查点
        if (
            self.config.enable_checkpoint
            and self._processed_rows % self.config.checkpoint_interval == 0
        ):
            self.checkpoint()

        return results

    def process_stream(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """流式处理单批数据"""
        return self.process_batch(df)

    def _process_factor(
        self, factor: StreamFactor, df: pd.DataFrame
    ) -> pd.DataFrame | None:
        """处理单个因子"""
        if df.empty:
            return None

        operator = self._operators.get(factor.name)
        if not operator:
            return None

        # 确保时间列为 Timestamp
        df = df.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        # 构造表达式求值所需的面板
        panel = self._prepare_panel(df)

        # 解析表达式
        expr_node = parse_expression(factor.expression)

        # 使用表达式求值器计算因子
        if self._evaluator is None:
            from ..advanced_mining.expression_evaluator import ExpressionEvaluator

            self._evaluator = ExpressionEvaluator(panel)
        else:
            # 更新 panel
            assert self._evaluator is not None
            self._evaluator.panel = panel

        # 使用表达式求值器计算因子
        assert self._evaluator is not None
        try:
            factor_df = self._evaluator.evaluate(expr_node)
            if factor_df is not None and not factor_df.empty:
                # 应用窗口规格
                return self._apply_window(factor_df, factor.window_spec)
        except Exception:
            logger.exception("因子 %s 表达式求值失败", factor.name)
            return None

        return None

    def _prepare_panel(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """准备面板数据"""
        panel = {}
        for col in df.columns:
            if col not in ["timestamp", "symbol"]:
                panel[col] = df.pivot(index="timestamp", columns="symbol", values=col)
        return panel

    def _apply_window(self, df: pd.DataFrame, window_spec: WindowSpec) -> pd.DataFrame:
        """应用窗口规格"""
        del window_spec  # 当前实现保留原面板，待窗口策略落地。
        # 简化：返回原数据，实际应根据窗口类型处理
        return df

    def get_factor_state(self, factor_name: str) -> FactorState | None:
        """获取因子状态"""
        if self._state_backend:
            return self._state_backend.load_state(factor_name)
        return None

    def save_factor_state(self, factor_name: str, state: FactorState) -> None:
        """保存因子状态"""
        if self._state_backend:
            self._state_backend.save_state(factor_name, state)

    def checkpoint(self) -> None:
        """执行检查点"""
        if self._state_backend:
            self._state_backend.checkpoint()
        logger.info(f"检查点完成，已处理 {self._processed_rows} 行")

    def shutdown(self) -> None:
        """关闭引擎"""
        self._running = False
        if self._state_backend:
            self._state_backend.close()
        logger.info("流式引擎已关闭")


# 便捷函数
def create_streaming_engine(
    state_backend: str = "memory",
    watermark_delay: str = "5min",
    alignment_tolerance: str = "1min",
) -> StreamingFactorEngine:
    """创建流式因子引擎便捷函数"""
    config = StreamingConfig(
        state_backend=state_backend,
        watermark_config={"delay": int(pd.Timedelta(watermark_delay).total_seconds())},
        alignment_config={"tolerance": alignment_tolerance},
    )
    return StreamingFactorEngine(config)


__all__ = [
    "ProcessingMode",
    "StreamingConfig",
    "StreamFactor",
    "StreamingFactorEngine",
    "create_streaming_engine",
]
