"""
GP v2.0 多目标优化基础目标函数模块。

定义了基础目标函数类和四大核心目标：
- ICIRObjective: 信息系数信息比率
- StabilityObjective: 因子稳定性
- DecayObjective: 因子衰减
- TurnoverObjective: 换手率惩罚
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _rank_average(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks; numerically identical to ``scipy.stats.rankdata``.

    Same algorithm scipy uses (stable argsort + tie-group boundaries), minus
    the per-call type checking.  ``rankdata`` cost 1.5 s of a 7.7 s mining run
    purely in call overhead for ~400-element vectors.
    """
    if values.size == 0:
        return values.copy()
    sorter = np.argsort(values, kind="mergesort")
    inverse: np.ndarray = np.empty(values.size, dtype=np.intp)
    inverse[sorter] = np.arange(values.size)
    ordered = values[sorter]
    is_new_group: np.ndarray = np.empty(values.size, dtype=bool)
    is_new_group[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=is_new_group[1:])
    dense_rank = np.cumsum(is_new_group)[inverse]
    boundaries: np.ndarray = np.append(np.flatnonzero(is_new_group), values.size)
    result: np.ndarray = 0.5 * (boundaries[dense_rank] + boundaries[dense_rank - 1] + 1)
    return result


def _rank_with_nan(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks over the non-NaN entries; NaN entries stay NaN.

    Matches ``pandas.Series.rank()`` defaults (``method="average"``,
    ``na_option="keep"``) without paying for a pandas object per call.
    """
    ranks: np.ndarray = np.full(values.shape, np.nan)
    valid = ~np.isnan(values)
    if valid.any():
        ranks[valid] = _rank_average(values[valid])
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of two equal-length arrays (NaN -> 0.0)."""
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = np.sqrt((x_centered ** 2).sum() * (y_centered ** 2).sum())
    if denominator <= 0:
        return 0.0
    return float((x_centered * y_centered).sum() / denominator)


def _pairwise_arrays(factor_values: np.ndarray, returns: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Positionally align two inputs and drop the NaN pairs between them."""
    x = np.asarray(factor_values, dtype=float).ravel()
    y = np.asarray(returns, dtype=float).ravel()
    # pandas aligns by index, so two different lengths only correlate on the
    # overlapping prefix.
    length = min(x.size, y.size)
    x, y = x[:length], y[:length]
    valid = ~np.isnan(x) & ~np.isnan(y)
    if valid.sum() < 2:
        return None
    return x[valid], y[valid]


def _rolling_pearson(x: np.ndarray, y: np.ndarray, window: int,
                     min_periods: int) -> np.ndarray:
    """Rolling Pearson correlation, equivalent to
    ``Series.rolling(window, min_periods).corr(other)``.

    pandas rebuilds a Rolling object (and several temporaries) per call; this
    is six cumulative sums plus one vectorised divide.  Both inputs are
    centred first so the sum-of-squares identity stays well conditioned.

    Equivalence to pandas is ~1e-9 relative, not bit-exact.  GP search is
    chaotic, so that is enough to change which individuals survive a run -
    the per-metric values are equivalent, the trajectory is not.  The
    numeric guard lives in
    ``tests/quant/factors/mining/test_scoring_numeric_equivalence.py``.
    """
    n = x.size
    out = np.full(n, np.nan)
    if n == 0:
        return out

    valid = ~np.isnan(x) & ~np.isnan(y)
    xv: np.ndarray = np.where(valid, x, 0.0)
    yv: np.ndarray = np.where(valid, y, 0.0)
    if valid.any():
        xv = np.where(valid, xv - xv[valid].mean(), 0.0)
        yv = np.where(valid, yv - yv[valid].mean(), 0.0)

    def _prefix(values: np.ndarray) -> np.ndarray:
        return np.concatenate(([0.0], np.cumsum(values)))  # type: ignore[no-any-return]

    cumulative_valid = _prefix(valid.astype(float))
    cumulative_x = _prefix(xv)
    cumulative_y = _prefix(yv)
    cumulative_xy = _prefix(xv * yv)
    cumulative_xx = _prefix(xv * xv)
    cumulative_yy = _prefix(yv * yv)

    ends = np.arange(n)
    starts = np.maximum(0, ends - window + 1)
    counts = cumulative_valid[ends + 1] - cumulative_valid[starts]
    usable = counts >= max(1, min_periods)
    if not usable.any():
        return out

    selected = np.nonzero(usable)[0]
    start = starts[selected]
    count = counts[selected]
    sum_x = cumulative_x[selected + 1] - cumulative_x[start]
    sum_y = cumulative_y[selected + 1] - cumulative_y[start]
    sum_xy = cumulative_xy[selected + 1] - cumulative_xy[start]
    sum_xx = cumulative_xx[selected + 1] - cumulative_xx[start]
    sum_yy = cumulative_yy[selected + 1] - cumulative_yy[start]

    covariance = sum_xy - sum_x * sum_y / count
    variance_x = sum_xx - sum_x * sum_x / count
    variance_y = sum_yy - sum_y * sum_y / count
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = np.sqrt(variance_x * variance_y)
        corr = np.where(spread > 0, covariance / spread, np.nan)
    out[selected] = corr
    return out


class ObjectiveType:
    """目标优化方向枚举"""
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class Objective:
    """目标函数基类"""

    def __init__(self, name: str = "", objective_type: str = "maximize", weight: float = 1.0, params: dict[str, Any] | None = None):
        self.name = name
        self.objective_type = objective_type
        self.weight = weight
        self.params = params or {}

    def compute(self, factor_values: np.ndarray, returns: np.ndarray) -> float:
        raise NotImplementedError

    def __call__(self, factor_values: np.ndarray, returns: np.ndarray) -> float:
        return self.compute(factor_values, returns)


class ICIRObjective(Objective):
    """ICIR 目标函数 - 基于 Spearman 秩相关"""

    def __init__(self, config: dict[str, Any] | None = None):
        config = config or {}
        super().__init__(
            name="ICIR",
            objective_type=ObjectiveType.MAXIMIZE,
            weight=config.get("weight", 1.0),
            params=config
        )
        self.min_periods = config.get("min_periods", 20)
        self.method = config.get("method", "spearman")

    def compute(self, factor_values: np.ndarray, returns: np.ndarray) -> float:
        if len(factor_values) < self.min_periods:
            return 0.0
        try:
            aligned = _pairwise_arrays(factor_values, returns)
            if aligned is None:
                return 0.0
            x, y = aligned

            if self.method == "spearman":
                # Ranking first and then asking pandas for "spearman" ranked
                # the same values twice; ranks are order-preserving so a
                # single ranking is equivalent and much cheaper.
                x, y = _rank_with_nan(x), _rank_with_nan(y)

            ic = _pearson(x, y)
            return float(ic) if not np.isnan(ic) else 0.0
        except Exception:
            return 0.0


class StabilityObjective(Objective):
    """稳定性目标函数 - 基于滚动窗口 IC 稳定性"""

    def __init__(self, config: dict[str, Any] | None = None):
        config = config or {}
        super().__init__(
            name="Stability",
            objective_type=ObjectiveType.MAXIMIZE,
            weight=config.get("weight", 1.0),
            params=config
        )
        self.window = config.get("window", 60)
        self.min_periods = config.get("min_periods", 20)

    def compute(self, factor_values: np.ndarray, returns: np.ndarray) -> float:
        if len(factor_values) < self.min_periods:
            return 0.0
        try:
            # 计算滚动 IC
            x = np.asarray(factor_values, dtype=float).ravel()
            y = np.asarray(returns, dtype=float).ravel()
            length = min(x.size, y.size)
            rolling_ic = _rolling_pearson(
                x[:length], y[:length], self.window, self.min_periods)
            ic_values = rolling_ic[~np.isnan(rolling_ic)]

            if len(ic_values) == 0:
                return 0.0

            # 稳定性 = 1 - IC 标准差 / |IC 均值|
            ic_mean = np.mean(ic_values)
            ic_std = np.std(ic_values)

            if abs(ic_mean) < 1e-8:
                return 0.0

            stability = 1.0 - min(ic_std / abs(ic_mean), 1.0)
            return float(stability)
        except Exception:
            return 0.0


class DecayObjective(Objective):
    """衰减目标函数 - 固定返回 0.5 作为基准"""

    def __init__(self, config: dict[str, Any] | None = None):
        config = config or {}
        super().__init__(
            name="Decay",
            objective_type=ObjectiveType.MAXIMIZE,
            weight=config.get("weight", 1.0),
            params=config
        )
        self.half_life = config.get("half_life", 20)
        self.max_lag = config.get("max_lag", 60)

    def compute(self, factor_values: np.ndarray, returns: np.ndarray) -> float:
        del factor_values, returns
        # 基准衰减分数
        return 0.5


class TurnoverObjective(Objective):
    """换手率惩罚目标函数 - 基于秩相关"""

    def __init__(self, config: dict[str, Any] | None = None):
        config = config or {}
        super().__init__(
            name="Turnover",
            objective_type=ObjectiveType.MINIMIZE,
            weight=config.get("weight", 1.0),
            params=config
        )
        self.window = config.get("window", 20)

    def compute(self, factor_values: np.ndarray, returns: np.ndarray) -> float:
        del returns
        if len(factor_values) < 2:
            return 1.0
        try:
            # autocorr(lag=1) is Pearson between the ranks and their shift.
            ranks = _rank_with_nan(np.asarray(factor_values, dtype=float).ravel())
            current, previous = ranks[1:], ranks[:-1]
            valid = ~np.isnan(current) & ~np.isnan(previous)
            if valid.sum() < 2:
                return 1.0

            rank_corr = _pearson(current[valid], previous[valid])
            if np.isnan(rank_corr):
                return 1.0

            # 用 1 减去秩自相关得到换手率
            turnover = 1.0 - rank_corr
            return float(max(turnover, 0.0))
        except Exception:
            return 1.0


# === Search module compatibility classes ===

@dataclass
class ObjectiveConfig:
    """目标函数配置"""
    name: str
    objective_type: str = "maximize"
    weight: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)


class FitnessObjective:
    """适配搜索模块的目标函数包装器"""

    def __init__(self, objective: Objective):
        self.objective = objective
        self.name = objective.name
        self.objective_type = objective.objective_type
        self.weight = objective.weight
        # Add direction property for NSGA2 compatibility
        self.direction = "maximize" if objective.objective_type == ObjectiveType.MAXIMIZE else "minimize"

    def compute(self, factor_values: np.ndarray, returns: np.ndarray) -> float:
        return self.objective.compute(factor_values, returns)

    def __call__(self, factor_values: np.ndarray, returns: np.ndarray) -> float:
        return self.compute(factor_values, returns)


def create_fitness_objective(config: ObjectiveConfig) -> FitnessObjective:
    """根据配置创建适配器目标函数"""
    obj_map = {
        "ICIR": ICIRObjective,
        "Stability": StabilityObjective,
        "Decay": DecayObjective,
        "Turnover": TurnoverObjective,
    }
    obj_class = obj_map.get(config.name)
    if obj_class is None:
        raise ValueError(f"Unknown objective: {config.name}")
    return FitnessObjective(obj_class(config.params))


class ObjectiveFactory:
    """目标函数工厂 - 创建多目标配置"""

    @staticmethod
    def create_multi_objective(configs: list[ObjectiveConfig]) -> list[FitnessObjective]:
        """创建多目标函数列表"""
        return [create_fitness_objective(c) for c in configs]

    @staticmethod
    def create_default_objectives(n: int = 4) -> list[FitnessObjective]:
        """创建默认多目标配置。

        复用 ``DEFAULT_MULTI_OBJECTIVE_CONFIGS`` 而不是就地重建：既有定义里
        Turnover 的方向是 minimize，就地重建会丢掉这个信息（原实现还传了
        ``ObjectiveConfig`` 不存在的 ``direction`` 字段，一调用就 TypeError）。
        """
        return ObjectiveFactory.create_multi_objective(
            list(DEFAULT_MULTI_OBJECTIVE_CONFIGS[:n]))


# Default multi-objective configs
DEFAULT_MULTI_OBJECTIVE_CONFIGS: list[ObjectiveConfig] = [
    ObjectiveConfig(name="ICIR", weight=1.0, objective_type="maximize", params={"min_periods": 20, "method": "spearman"}),
    ObjectiveConfig(name="Stability", weight=1.0, objective_type="maximize", params={"window": 60, "min_periods": 20}),
    ObjectiveConfig(name="Decay", weight=1.0, objective_type="maximize", params={"half_life": 20, "max_lag": 60}),
    ObjectiveConfig(name="Turnover", weight=1.0, objective_type="minimize", params={"window": 20}),
]


# Standalone function for backwards compatibility
def create_default_objectives(n: int = 4) -> list[FitnessObjective]:
    """创建默认多目标配置"""
    return ObjectiveFactory.create_default_objectives(n)


__all__ = [
    "ObjectiveType",
    "Objective",
    "ICIRObjective",
    "StabilityObjective",
    "DecayObjective",
    "TurnoverObjective",
    "ObjectiveConfig",
    "FitnessObjective",
    "create_fitness_objective",
    "ObjectiveFactory",
    "DEFAULT_MULTI_OBJECTIVE_CONFIGS",
    "create_default_objectives",
]
