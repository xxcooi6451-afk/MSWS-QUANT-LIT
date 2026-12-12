# streaming/core.py - 流式因子引擎核心类型与接口
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd

try:
    import pyarrow as pa  # type: ignore
    ARROW_AVAILABLE = True
except ImportError:
    ARROW_AVAILABLE = False
    pa = None

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

try:
    import rocksdb  # type: ignore
    ROCKSDB_AVAILABLE = True
except ImportError:
    ROCKSDB_AVAILABLE = False
    rocksdb = None


class WindowType(Enum):
    """窗口类型"""
    SLIDING = "sliding"
    TUMBLING = "tumbling"
    SESSION = "session"
    COUNT = "count"


class AggregationType(Enum):
    """聚合类型"""
    SUM = "sum"
    MEAN = "mean"
    MIN = "min"
    MAX = "max"
    STD = "std"
    VAR = "var"
    COUNT = "count"
    FIRST = "first"
    LAST = "last"
    CUSTOM = "custom"


@dataclass(frozen=True)
class WindowSpec:
    """窗口规格"""
    window_type: WindowType = WindowType.SLIDING
    size: int = 20
    step: int = 1
    time_unit: str = "row"
    start_offset: int = 0
    min_periods: int | None = None


@dataclass
class FactorState:
    """因子计算状态"""
    factor_name: str
    expression: str
    window_spec: WindowSpec
    current_value: pd.DataFrame
    state_data: dict[str, Any]
    last_timestamp: pd.Timestamp | None = None
    row_count: int = 0
    is_initialized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "expression": self.expression,
            "window_spec": {
                "window_type": self.window_spec.window_type.value,
                "size": self.window_spec.size,
                "step": self.window_spec.step,
                "time_unit": self.window_spec.time_unit,
                "start_offset": self.window_spec.start_offset,
                "min_periods": self.window_spec.min_periods,
            },
            "current_value": self.current_value.to_dict() if not self.current_value.empty else {},
            "state_data": self.state_data,
            "last_timestamp": self.last_timestamp.isoformat() if self.last_timestamp else None,
            "row_count": self.row_count,
            "is_initialized": self.is_initialized,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorState:
        window_spec = WindowSpec(
            window_type=WindowType(data["window_spec"]["window_type"]),
            size=data["window_spec"]["size"],
            step=data["window_spec"]["step"],
            time_unit=data["window_spec"]["time_unit"],
            start_offset=data["window_spec"]["start_offset"],
            min_periods=data["window_spec"]["min_periods"],
        )
        return cls(
            factor_name=data["factor_name"],
            expression=data["expression"],
            window_spec=window_spec,
            current_value=pd.DataFrame(data["current_value"]),
            state_data=data["state_data"],
            last_timestamp=pd.Timestamp(data["last_timestamp"]) if data["last_timestamp"] else None,
            row_count=data["row_count"],
            is_initialized=data["is_initialized"],
        )


class IncrementalOperator(ABC):
    """增量算子抽象基类"""

    @abstractmethod
    def initialize(self, window_spec: WindowSpec) -> dict[str, Any]:
        """初始化算子状态"""

    @abstractmethod
    def update(self, state: dict[str, Any], new_data: pd.Series, timestamp: pd.Timestamp) -> tuple[pd.Series, dict[str, Any]]:
        """增量更新"""

    @abstractmethod
    def finalize(self, state: dict[str, Any]) -> pd.Series:
        """完成计算，返回最终结果"""

    @abstractmethod
    def get_state_schema(self) -> dict[str, type]:
        """返回状态结构定义"""


class StateBackend(ABC):
    """状态存储后端抽象基类"""

    @abstractmethod
    def initialize(self) -> None:
        pass

    @abstractmethod
    def save_state(self, key: str, state: FactorState) -> None:
        pass

    @abstractmethod
    def load_state(self, key: str) -> FactorState | None:
        pass

    @abstractmethod
    def delete_state(self, key: str) -> bool:
        pass

    @abstractmethod
    def list_states(self, prefix: str = "") -> list[str]:
        pass

    @abstractmethod
    def checkpoint(self) -> None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass


class InMemoryStateBackend(StateBackend):
    """内存状态后端 (开发/测试用)"""

    def __init__(self) -> None:
        self._states: dict[str, FactorState] = {}

    def initialize(self) -> None:
        self._states.clear()

    def save_state(self, key: str, state: FactorState) -> None:
        self._states[key] = state

    def load_state(self, key: str) -> FactorState | None:
        return self._states.get(key)

    def delete_state(self, key: str) -> bool:
        if key in self._states:
            del self._states[key]
            return True
        return False

    def list_states(self, prefix: str = "") -> list[str]:
        return [k for k in self._states if k.startswith(prefix)]

    def checkpoint(self) -> None:
        pass

    def close(self) -> None:
        self._states.clear()


# Redis 状态后端
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

if REDIS_AVAILABLE:
    class RedisStateBackend(StateBackend):
        """Redis 状态后端 (热数据)"""

        def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0,
                     password: str | None = None, key_prefix: str = "factor:state:") -> None:
            self._client = redis.Redis(
                host=host, port=port, db=db, password=password,
                decode_responses=False,
                socket_timeout=5, socket_connect_timeout=5
            )
            self._prefix = key_prefix

        def initialize(self) -> None:
            self._client.ping()

        def _key(self, key: str) -> str:
            return f"{self._prefix}{key}"

        def save_state(self, key: str, state: FactorState) -> None:
            data = json.dumps(state.to_dict()).encode("utf-8")
            self._client.set(self._key(key), data)

        def load_state(self, key: str) -> FactorState | None:
            data = self._client.get(self._key(key))
            if data is None:
                return None
            return FactorState.from_dict(json.loads(data.decode("utf-8")))

        def delete_state(self, key: str) -> bool:
            return bool(self._client.delete(self._key(key)))

        def list_states(self, prefix: str = "") -> list[str]:
            pattern = f"{self._prefix}{prefix}*"
            keys = self._client.keys(pattern)
            return [k.decode("utf-8").replace(self._prefix, "") for k in keys]

        def checkpoint(self) -> None:
            self._client.bgsave()

        def close(self) -> None:
            self._client.close()


# RocksDB 状态后端
try:
    import rocksdb
    ROCKSDB_AVAILABLE = True
except ImportError:
    ROCKSDB_AVAILABLE = False
    rocksdb = None

if ROCKSDB_AVAILABLE:
    class RocksDBStateBackend(StateBackend):
        def __init__(self, path: str, prefix: str = "factor:state:") -> None:
            self._db = rocksdb.DB(path, rocksdb.Options(create_if_missing=True))
            self._prefix = prefix

        def _key(self, key: str) -> bytes:
            return f"{self._prefix}{key}".encode()

        def initialize(self) -> None:
            pass

        def save_state(self, key: str, state: FactorState) -> None:
            data = json.dumps(state.to_dict()).encode("utf-8")
            self._db.put(self._key(key), data)

        def load_state(self, key: str) -> FactorState | None:
            data = self._db.get(self._key(key))
            if data is None:
                return None
            return FactorState.from_dict(json.loads(data.decode("utf-8")))

        def delete_state(self, key: str) -> bool:
            self._db.delete(self._key(key))
            return True

        def list_states(self, prefix: str = "") -> list[str]:
            pattern = (self._prefix + prefix).encode("utf-8")
            it = self._db.iterkeys()
            it.seek(pattern)
            keys = []
            for k in it:
                if k.startswith(pattern):
                    keys.append(k.decode("utf-8").replace(self._prefix, ""))
                else:
                    break
            return keys

        def checkpoint(self) -> None:
            self._db.flush()

        def close(self) -> None:
            self._db.close()


# Emit the tiered-backend no-op warning at most once per process.
_TIERED_WARNED = False


class TieredStateBackend(StateBackend):
    """分层状态后端: Redis (热) + RocksDB (冷)"""

    def __init__(self,
                 redis_config: dict[str, Any] | None = None,
                 rocksdb_path: str | None = None,
                 hot_threshold: int = 1000):
        self._hot = None
        self._cold = None
        self._hot_threshold = hot_threshold
        self._access_count: dict[str, int] = {}

        if redis is not None and REDIS_AVAILABLE and redis_config:
            self._hot = RedisStateBackend(**redis_config)

        if rocksdb is not None and ROCKSDB_AVAILABLE and rocksdb_path is not None:
            self._cold = RocksDBStateBackend(rocksdb_path)

        if self._hot is None and self._cold is None:
            # Both optional backends missing (no redis / no rocksdb): every
            # operation becomes a silent no-op, so state is silently LOST.
            # Warn once instead of pretending persistence works.
            global _TIERED_WARNED
            if not _TIERED_WARNED:
                import warnings

                warnings.warn(
                    "TieredStateBackend has neither redis nor rocksdb available; "
                    "state operations are no-ops and nothing will be persisted",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _TIERED_WARNED = True

    def _inc_access(self, key: str) -> None:
        self._access_count[key] = self._access_count.get(key, 0) + 1

    def _maybe_promote(self, key: str) -> None:
        if self._hot and self._cold and key in self._access_count:
            if self._access_count[key] >= self._hot_threshold:
                state = self._cold.load_state(key)
                if state:
                    self._hot.save_state(key, state)
                    self._cold.delete_state(key)

    def _maybe_demote(self, key: str) -> None:
        if self._hot and self._cold and key in self._access_count:
            if self._access_count[key] < self._hot_threshold // 2:
                state = self._hot.load_state(key)
                if state:
                    self._cold.save_state(key, state)
                    self._hot.delete_state(key)

    def initialize(self) -> None:
        if self._hot:
            self._hot.initialize()
        if self._cold:
            self._cold.initialize()

    def save_state(self, key: str, state: FactorState) -> None:
        self._inc_access(key)
        # 默认存入冷存储，热数据由 _maybe_promote 处理
        if self._cold:
            self._cold.save_state(key, state)
        elif self._hot:
            self._hot.save_state(key, state)
        self._maybe_promote(key)

    def load_state(self, key: str) -> FactorState | None:
        self._inc_access(key)
        # 先查热存储
        if self._hot:
            state = self._hot.load_state(key)
            if state:
                return state
        # 再查冷存储
        if self._cold:
            return self._cold.load_state(key)
        return None

    def delete_state(self, key: str) -> bool:
        result = False
        if self._hot:
            result = self._hot.delete_state(key) or result
        if self._cold:
            result = self._cold.delete_state(key) or result
        return result

    def list_states(self, prefix: str = "") -> list[str]:
        keys = set()
        if self._hot:
            keys.update(self._hot.list_states(prefix))
        if self._cold:
            keys.update(self._cold.list_states(prefix))
        return list(keys)

    def checkpoint(self) -> None:
        if self._hot:
            self._hot.checkpoint()
        if self._cold:
            self._cold.checkpoint()

    def close(self) -> None:
        if self._hot:
            self._hot.close()
        if self._cold:
            self._cold.close()


__all__ = [
    "WindowType", "AggregationType", "WindowSpec", "FactorState",
    "IncrementalOperator", "StateBackend", "InMemoryStateBackend",
    "TieredStateBackend",
]
if REDIS_AVAILABLE:
    __all__.append("RedisStateBackend")
if ROCKSDB_AVAILABLE:
    __all__.append("RocksDBStateBackend")
