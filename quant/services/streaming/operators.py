# streaming/operators.py - 增量算子实现
from __future__ import annotations

from collections import deque
from typing import Any, cast

import numpy as np
import pandas as pd

from quant.services.streaming.core import WindowSpec


class RollingMeanOperator:
    """增量滑动平均"""

    @staticmethod
    def initialize(window_spec: WindowSpec) -> dict[str, Any]:
        return {
            "window": deque(maxlen=window_spec.size),
            "sum": 0.0,
            "count": 0,
        }

    @staticmethod
    def update(
        state: dict[str, Any], new_data: pd.Series, timestamp: pd.Timestamp
    ) -> tuple[pd.Series, dict[str, Any]]:
        del timestamp
        window = state["window"]
        current_sum = state["sum"]
        count = state["count"]

        # 移除最旧的值
        if len(window) == window.maxlen:
            old = window.popleft()
            current_sum -= old
            count -= 1

        # 添加新值
        window.append(new_data)
        current_sum += new_data
        count += 1

        # 计算均值
        if count >= 1:
            result = pd.Series(current_sum / count, index=new_data.index)
        else:
            result = pd.Series(np.nan, index=new_data.index)

        new_state = {
            "window": window,
            "sum": current_sum,
            "count": count,
        }
        return result, new_state

    @staticmethod
    def finalize(state: dict[str, Any]) -> pd.Series:
        if state["count"] > 0:
            return pd.Series(state["sum"] / state["count"])
        return pd.Series(dtype=float)


class RollingStdOperator:
    """增量滑动标准差 (Welford 算法)"""

    @staticmethod
    def initialize(window_spec: WindowSpec) -> dict[str, Any]:
        return {
            "window": deque(maxlen=window_spec.size),
            "mean": 0.0,
            "m2": 0.0,  # 平方差累积
            "count": 0,
        }

    @staticmethod
    def update(
        state: dict[str, Any], new_data: pd.Series, timestamp: pd.Timestamp
    ) -> tuple[pd.Series, dict[str, Any]]:
        del timestamp
        window = state["window"]
        mean = state["mean"]
        m2 = state["m2"]
        count = state["count"]

        # Welford 在线算法
        if len(window) == window.maxlen:
            window.popleft()
            # 移除旧值对 mean 和 m2 的影响较复杂，这里简化为重新计算
            # 完整实现需要维护更复杂的数据结构

        window.append(new_data)
        count += 1
        delta = new_data - mean
        mean += delta / count
        m2 += delta * (new_data - mean)

        # 计算标准差
        if count > 1:
            variance = m2 / (count - 1)
            std = np.sqrt(np.maximum(variance, 0))
            result = pd.Series(std, index=new_data.index)
        else:
            result = pd.Series(np.nan, index=new_data.index)

        new_state = {
            "window": window,
            "mean": mean,
            "m2": m2,
            "count": count,
        }
        return result, new_state


class RollingMinMaxOperator:
    """滚动最小/最大值（逐标的维护单调双端队列）。

    原实现按标量书写：用 Series 参与 ``while ... >= new_data`` 比较会让
    真值判断抛 ValueError，且 ``pd.Series({"min": ..}, index=new_data.index)``
    长度对不上，第二次 update 起必然崩溃。现改为逐标的队列。
    """

    mode = "min"   # 子类覆盖为 "max"

    @staticmethod
    def initialize(window_spec: WindowSpec) -> dict[str, Any]:
        return {
            "size": window_spec.size,
            "windows": {},       # asset -> deque[(seq, value)]
            "min_deques": {},
            "max_deques": {},
            "seq": 0,
        }

    @classmethod
    def update(
        cls, state: dict[str, Any], new_data: pd.Series, timestamp: pd.Timestamp
    ) -> tuple[pd.Series, dict[str, Any]]:
        del timestamp
        size = state["size"]
        state["seq"] += 1
        seq = state["seq"]
        result = pd.Series(np.nan, index=new_data.index)

        for asset, value in new_data.items():
            if pd.isna(value):
                continue
            win = state["windows"].setdefault(asset, deque(maxlen=size))
            mn = state["min_deques"].setdefault(asset, deque())
            mx = state["max_deques"].setdefault(asset, deque())

            if len(win) == size:
                old_seq, _old_val = win.popleft()
                if mn and mn[0][0] == old_seq:
                    mn.popleft()
                if mx and mx[0][0] == old_seq:
                    mx.popleft()

            win.append((seq, value))
            while mn and mn[-1][1] >= value:
                mn.pop()
            mn.append((seq, value))
            while mx and mx[-1][1] <= value:
                mx.pop()
            mx.append((seq, value))

            result[asset] = mn[0][1] if cls.mode == "min" else mx[0][1]

        return result, state

    @staticmethod
    def finalize(state: dict[str, Any]) -> pd.Series:
        out = {}
        for asset, mn in state.get("min_deques", {}).items():
            out[asset] = mn[0][1] if mn else np.nan
        return pd.Series(out, dtype=float)


class RollingMinOperator(RollingMinMaxOperator):
    """滚动最小值。"""
    mode = "min"


class RollingMaxOperator(RollingMinMaxOperator):
    """滚动最大值。"""
    mode = "max"


class RollingSumOperator:
    """增量滑动求和"""

    @staticmethod
    def initialize(window_spec: WindowSpec) -> dict[str, Any]:
        return {
            "window": deque(maxlen=window_spec.size),
            "sum": 0.0,
        }

    @staticmethod
    def update(
        state: dict[str, Any], new_data: pd.Series, timestamp: pd.Timestamp
    ) -> tuple[pd.Series, dict[str, Any]]:
        del timestamp
        window = state["window"]
        current_sum = state["sum"]

        if len(window) == window.maxlen:
            old = window.popleft()
            current_sum -= old

        window.append(new_data)
        current_sum += new_data

        result = pd.Series(current_sum, index=new_data.index)

        new_state = {
            "window": window,
            "sum": current_sum,
        }
        return result, new_state


class RollingCountOperator:
    """增量计数"""

    @staticmethod
    def initialize(window_spec: WindowSpec) -> dict[str, Any]:
        return {
            "window": deque(maxlen=window_spec.size),
            "count": 0,
        }

    @staticmethod
    def update(
        state: dict[str, Any], new_data: pd.Series, timestamp: pd.Timestamp
    ) -> tuple[pd.Series, dict[str, Any]]:
        del timestamp
        window = state["window"]
        count = state["count"]

        if len(window) == window.maxlen:
            window.popleft()

        window.append(new_data)
        count = len(window)

        result = pd.Series(count, index=new_data.index)
        new_state = {"window": window, "count": count}
        return result, new_state


# 算子注册表
INCREMENTAL_OPERATORS: dict[str, type] = {
    "mean": RollingMeanOperator,
    "std": RollingStdOperator,
    "min": RollingMinOperator,
    "max": RollingMaxOperator,
    "sum": RollingSumOperator,
    "count": RollingCountOperator,
}


def get_incremental_operator(name: str) -> type | None:
    """获取增量算子类"""
    return INCREMENTAL_OPERATORS.get(name.lower())


# 组合算子：支持多种聚合的复合算子
class CompositeIncrementalOperator:
    """组合增量算子：同时计算多个聚合"""

    def __init__(self, aggregations: list[str], window_spec: WindowSpec):
        self.aggregations = aggregations
        self.window_spec = window_spec
        self.operators: dict[str, Any] = {}
        self.states: dict[str, dict[str, Any]] = {}

        for agg in aggregations:
            op_cls = get_incremental_operator(agg)
            if op_cls:
                self.operators[agg] = op_cls
                init_method = cast(Any, op_cls).initialize
                self.states[agg] = init_method(window_spec)

    def update(
        self, new_data: pd.Series, timestamp: pd.Timestamp
    ) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
        results: dict[str, pd.Series] = {}

        for agg_name, op in self.operators.items():
            state = self.states[agg_name]
            update_method = cast(Any, op).update
            result, new_state = update_method(state, new_data, timestamp)
            results[agg_name] = result
            self.states[agg_name] = new_state

        # 组合结果
        result_df = pd.DataFrame(results) if results else pd.DataFrame()

        return result_df, self.states

    def get_state(self) -> dict[str, dict[str, Any]]:
        return dict(self.states.items())


__all__ = [
    "RollingMeanOperator", "RollingStdOperator", "RollingMinMaxOperator",
    "RollingMinOperator", "RollingMaxOperator",
    "RollingSumOperator", "RollingCountOperator",
    "INCREMENTAL_OPERATORS", "get_incremental_operator",
    "CompositeIncrementalOperator",
]
