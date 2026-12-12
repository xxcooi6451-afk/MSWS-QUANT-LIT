# streaming/alignment.py - 水印/对齐管理
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing import Any

import pandas as pd


class WatermarkStrategy(Enum):
    """水印策略"""
    FIXED_DELAY = "fixed_delay"
    PERCENTILE = "percentile"
    PUNCTUATED = "punctuated"


@dataclass
class WatermarkConfig:
    """水印配置"""
    strategy: WatermarkStrategy = WatermarkStrategy.FIXED_DELAY
    delay: timedelta = field(default_factory=lambda: timedelta(minutes=5))
    percentile: float = 0.95
    allowed_lateness: timedelta = field(default_factory=lambda: timedelta(minutes=10))

    def __post_init__(self) -> None:
        if isinstance(self.delay, (int, float)):
            self.delay = timedelta(seconds=self.delay)


@dataclass
class AlignmentConfig:
    """对齐配置"""
    time_column: str = "timestamp"
    key_columns: list[str] = field(default_factory=list)
    tolerance: str = "1min"
    fill_method: str = "ffill"


class WatermarkManager:
    """水印管理器"""

    def __init__(self, config: WatermarkConfig) -> None:
        self.config = config
        self._max_timestamp: pd.Timestamp | None = None
        self._timestamp_buffer: list[pd.Timestamp] = []
        self._buffer_size = 1000

    def update(self, timestamp: pd.Timestamp) -> pd.Timestamp:
        self._max_timestamp = max(self._max_timestamp, timestamp) if self._max_timestamp else timestamp
        self._timestamp_buffer.append(timestamp)

        if len(self._timestamp_buffer) > self._buffer_size:
            self._timestamp_buffer.pop(0)

        delay = self.config.delay
        if isinstance(delay, (int, float)):
            delay = timedelta(seconds=delay)

        if self.config.strategy == WatermarkStrategy.FIXED_DELAY:
            return self._max_timestamp - delay
        if (
            self.config.strategy == WatermarkStrategy.PERCENTILE
            and len(self._timestamp_buffer) >= 10
        ):
            sorted_ts = sorted(self._timestamp_buffer)
            idx = int(len(sorted_ts) * self.config.percentile)
            return sorted_ts[idx] - delay
        return self._max_timestamp - delay

    def get_watermark(self) -> pd.Timestamp | None:
        if self._max_timestamp is None:
            return None
        return self._max_timestamp - self.config.delay

    def is_late(self, timestamp: pd.Timestamp, watermark: pd.Timestamp) -> bool:
        return bool(timestamp < watermark)

    def is_allowed_late(self, timestamp: pd.Timestamp, watermark: pd.Timestamp) -> bool:
        # 事件在允许延迟窗口内：timestamp 在 [watermark - allowed_lateness, watermark) 之间
        return bool((timestamp >= watermark - self.config.allowed_lateness) and (timestamp < watermark))


class AlignmentManager:
    """数据对齐管理器"""

    def __init__(self, config: AlignmentConfig) -> None:
        self.config = config
        self._buffers: dict[tuple[Any, ...], list[pd.DataFrame]] = defaultdict(list)
        self._last_emit: dict[tuple[Any, ...], pd.Timestamp] = {}

    def _get_key(self, row: pd.Series) -> tuple[Any, ...]:
        if not self.config.key_columns:
            return ("_global_",)
        return tuple(row[col] for col in self.config.key_columns)

    def add_data(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        df = df.copy()
        df[self.config.time_column] = pd.to_datetime(df[self.config.time_column])
        df = df.sort_values(self.config.time_column)

        # 保留原始 dtypes 以避免 row.to_frame().T 导致的 object 类型转换
        dtypes = df.dtypes.to_dict()

        for _, row in df.iterrows():
            key = self._get_key(row)
            # 使用单行 DataFrame 构造，保留 dtypes
            row_df = pd.DataFrame([row.values], columns=df.columns, index=[0])
            row_df = row_df.astype(dtypes)
            self._buffers[key].append(row_df)

        return self._emit_aligned()

    def _emit_aligned(self) -> pd.DataFrame:
        all_results = []

        for key, buffers in self._buffers.items():
            if not buffers:
                continue

            combined = pd.concat(buffers, ignore_index=True)
            combined = combined.sort_values(self.config.time_column)

            if self.config.tolerance and self.config.key_columns:
                freq = self.config.tolerance
                combined = combined.set_index(self.config.time_column)
                combined.index = pd.to_datetime(combined.index)
                combined = combined.groupby(self.config.key_columns).resample(freq).agg("last").reset_index()

                # 填充缺失值 - 修复：保留 key_columns 和 time_column
                key_cols = self.config.key_columns
                time_col = self.config.time_column
                other_cols = [c for c in combined.columns if c not in key_cols and c != time_col]

                if self.config.fill_method == "ffill":
                    filled = combined.groupby(key_cols)[other_cols].ffill()
                    combined = pd.concat([combined[key_cols + [time_col]], filled], axis=1)
                elif self.config.fill_method == "bfill":
                    filled = combined.groupby(key_cols)[other_cols].bfill()
                    combined = pd.concat([combined[key_cols + [time_col]], filled], axis=1)
                elif self.config.fill_method == "interpolate":
                    numeric_cols = [c for c in other_cols if pd.api.types.is_numeric_dtype(combined[c])]
                    # time-weighted interpolation requires DatetimeIndex
                    def _interpolate_group(
                        g: pd.DataFrame, time_col: str = time_col, numeric_cols: list[str] = numeric_cols
                    ) -> pd.DataFrame:
                        g = g.set_index(time_col)
                        g[numeric_cols] = g[numeric_cols].interpolate(method="time")
                        return g.reset_index()
                    # 修复：保留 key_cols
                    interpolated = combined.groupby(key_cols).apply(_interpolate_group).reset_index(drop=True)
                    combined = pd.concat([combined[key_cols + [time_col]], interpolated[numeric_cols]], axis=1)

            all_results.append(combined)
            self._last_emit[key] = combined[self.config.time_column].max() if not combined.empty else None

        self._buffers.clear()

        if all_results:
            # 按时间戳排序结果，确保单调递增
            result = pd.concat(all_results, ignore_index=True)
            return result.sort_values(self.config.time_column).reset_index(drop=True)
        return pd.DataFrame()


class TemporalJoinManager:
    """时序连接管理器：支持流式 ASOF/窗口连接"""

    def __init__(self, left_config: AlignmentConfig, right_config: AlignmentConfig,
                 join_type: str = "asof", direction: str = "backward"):
        self.left_config = left_config
        self.right_config = right_config
        self.join_type = join_type
        self.direction = direction
        self._right_buffer: list[pd.DataFrame] = []

    def add_right_data(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        df = df.copy()
        df[self.right_config.time_column] = pd.to_datetime(df[self.right_config.time_column])
        df = df.sort_values(self.right_config.time_column)
        self._right_buffer.append(df)
        if len(self._right_buffer) > 10:
            self._right_buffer = self._right_buffer[-10:]

    def join(self, left_df: pd.DataFrame) -> pd.DataFrame:
        if left_df.empty:
            return left_df

        if not self._right_buffer:
            return left_df

        right_df = pd.concat(self._right_buffer, ignore_index=True)
        right_df = right_df.sort_values(self.right_config.time_column)

        left_df = left_df.copy()
        left_df[self.left_config.time_column] = pd.to_datetime(left_df[self.left_config.time_column])
        left_df = left_df.sort_values(self.left_config.time_column)

        if self.join_type == "asof":
            merged = pd.merge_asof(
                left_df, right_df,
                left_on=self.left_config.time_column,
                right_on=self.right_config.time_column,
                by=self.left_config.key_columns or None,
                direction=self.direction,
                tolerance=pd.Timedelta(self.left_config.tolerance) if self.left_config.tolerance else None,
            )
        else:
            merged = pd.merge(
                left_df, right_df,
                left_on=self.left_config.key_columns,
                right_on=self.right_config.key_columns,
                how="left",
            )

        return merged


class StreamAligner:
    """流式数据对齐器：综合水印、对齐、连接"""

    def __init__(self,
                 watermark_config: dict[str, Any] | None = None,
                 alignment_config: dict[str, Any] | None = None):
        # 处理 delay_seconds -> delay 的兼容性
        wc = watermark_config or {}
        if "delay_seconds" in wc and "delay" not in wc:
            wc = wc.copy()
            wc["delay"] = wc.pop("delay_seconds")
        self.watermark = WatermarkManager(
            WatermarkConfig(**wc)
        )
        self.aligner = AlignmentManager(
            AlignmentConfig(**(alignment_config or {}))
        )
        self._event_time = None

    def process(self, df: pd.DataFrame, time_col: str = "timestamp") -> pd.DataFrame:
        if df.empty:
            return df

        df = df.copy()
        df[time_col] = pd.to_datetime(df[time_col])

        max_ts = df[time_col].max()
        watermark = self.watermark.update(max_ts)

        if self.watermark.config.strategy != WatermarkStrategy.FIXED_DELAY:  # Use enum comparison
            late_mask = df[time_col] < watermark
            if late_mask.any():
                df = df[~late_mask].copy()

        return self.aligner.add_data(df)



__all__ = [
    "WatermarkStrategy", "WatermarkConfig", "WatermarkManager",
    "AlignmentConfig", "AlignmentManager", "TemporalJoinManager",
    "StreamAligner",
]
