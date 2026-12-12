"""M1 多因子归因数据模型。

设计原则：
  1. 不可变（frozen dataclass）—— 与 S1 一致
  2. 时间序列对齐 —— 所有时间序列按 ISO 日期升序
  3. 因子命名标准化：market / smb / hml / mom / qmj / rf
  4. 暴露对齐：暴露日期必须 ≤ 因子收益日期 + 1（防 look-ahead）

版本演进：本文件任何字段变更需递增 MODULE_VERSION
"""
from __future__ import annotations

import datetime
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from quant.exceptions import ConfigurationError, DataError

MODULE_VERSION = "1.0.0"


# ── 标准因子枚举 ─────────────────────────────────────────────────────────────

# Fama-French 5 因子 + Momentum + RF + 市场超额
STANDARD_FACTORS: frozenset[str] = frozenset({
    "mkt_excess",  # 市场超额收益 R_mkt - R_f
    "smb",         # Small Minus Big（规模）
    "hml",         # High Minus Low（价值）
    "rmw",         # Robust Minus Weak（盈利能力）
    "cma",         # Conservative Minus Aggressive（投资风格）
    "mom",         # Momentum（动量）
    "rf",          # 无风险利率
})

# 必须存在的最小因子集
REQUIRED_FACTORS: frozenset[str] = frozenset({"mkt_excess", "rf"})


# ── 因子收益率序列 ───────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class FactorReturns:
    """每日因子收益率矩阵。

    每行 = 一天的因子收益。
    因子名 ∈ STANDARD_FACTORS。
    日期严格升序、无重复。
    """
    dates: tuple[str, ...]               # YYYY-MM-DD 升序
    values: tuple[tuple[float, ...], ...]  # values[i] 是 dates[i] 当天的因子收益
    factor_names: tuple[str, ...] = ()   # 因子名（与 values 列对齐）；空 = 未知

    def __post_init__(self) -> None:
        if len(self.dates) != len(self.values):
            raise DataError(
                f"dates({len(self.dates)}) 与 values({len(self.values)}) 长度不一致"
            )
        n_cols = len(self.values[0]) if self.values else 0
        if self.factor_names:
            if len(self.factor_names) != n_cols:
                raise ConfigurationError(
                    f"factor_names({len(self.factor_names)}) 与 values 列数"
                    f"({n_cols}) 不一致"
                )
            # 因子名重名校验
            if len(set(self.factor_names)) != len(self.factor_names):
                raise ConfigurationError(f"因子名重复: {list(self.factor_names)}")
        # 日期升序校验
        prev = ""
        for d in self.dates:
            if d <= prev:
                raise DataError(f"日期非严格升序或重复: {prev} -> {d}")
            prev = d
            # 日期格式
            try:
                datetime.date.fromisoformat(d)
            except ValueError as e:
                raise DataError(f"日期格式非法: {d!r}") from e
        # 收益率有限值校验
        for i, vals in enumerate(self.values):
            for v in vals:
                if not math.isfinite(v):
                    raise DataError(f"{self.dates[i]} 因子收益非有限值: {v}")
                if not (-1.0 <= v <= 10.0):  # 范围 -100% ~ +1000%（防止浮点错）
                    raise DataError(
                        f"{self.dates[i]} 因子收益 {v} 超出合理范围"
                    )

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def get_row(self, date: str) -> tuple[float, ...]:
        """按日期获取因子收益行。"""
        try:
            idx = self.dates.index(date)
        except ValueError as e:
            raise KeyError(f"日期不在序列中: {date}") from e
        return self.values[idx]

    def subset(self, start: str, end: str) -> FactorReturns:
        """按日期区间切片（闭区间）。"""
        new_dates, new_vals = [], []
        for d, v in zip(self.dates, self.values, strict=False):
            if start <= d <= end:
                new_dates.append(d)
                new_vals.append(v)
        return FactorReturns(dates=tuple(new_dates), values=tuple(new_vals))

    @classmethod
    def from_dict(cls, d: Mapping[str, Mapping[str, float]]) -> FactorReturns:
        """从 {date: {factor: return}} 构造。

        因子列顺序：先按传入的因子顺序，再补齐空缺为 0。
        """
        if not d:
            return cls(dates=(), values=())
        # 推断因子列（保持插入顺序）
        factors: list[str] = []
        seen = set()
        for vals in d.values():
            for k in vals:
                if k not in seen:
                    factors.append(k)
                    seen.add(k)
        dates = sorted(d.keys())
        values = []
        for date in dates:
            row = d[date]
            values.append(tuple(float(row.get(f, 0.0)) for f in factors))
        return cls(dates=tuple(dates), values=tuple(values), factor_names=tuple(factors))

    def to_dict(self, factor_names: list[str] | None = None) -> dict[str, dict[str, float]]:
        """转为 {date: {factor: return}}。"""
        if factor_names is None:
            if self.factor_names:
                factor_names = list(self.factor_names)
            else:
                if not self.values:
                    return {}
                factor_names = [f"factor_{i}" for i in range(len(self.values[0]))]
        return {
            d: dict(zip(factor_names, vals, strict=False))
            for d, vals in zip(self.dates, self.values, strict=False)
        }


# ── 组合因子暴露 ─────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class PortfolioExposures:
    """组合的因子暴露序列（每日 β）。

    与 FactorReturns 对齐：
      - exposures 的日期 ≤ 对应因子收益日期（防 look-ahead bias）
      - 通常暴露滞后一期（T 日暴露 × T+1 日因子收益）

    暴露单位：
      - mkt_excess / smb / hml / mom：标准化 β（无单位）
      - rmw / cma：标准化 β
      - rf：组合对无风险利率的暴露（通常 0）
    """
    dates: tuple[str, ...]
    values: tuple[tuple[float, ...], ...]  # values[i] = dates[i] 当天的因子暴露

    def __post_init__(self) -> None:
        if len(self.dates) != len(self.values):
            raise DataError("dates 与 values 长度不一致")
        prev = ""
        for d in self.dates:
            if d <= prev:
                raise DataError(f"暴露日期非严格升序: {prev} -> {d}")
            prev = d
        # 暴露合理性校验（|β| <= 10 防止异常值）
        for i, vals in enumerate(self.values):
            for v in vals:
                if not (-10.0 <= v <= 10.0):
                    raise DataError(
                        f"{self.dates[i]} 暴露 {v} 超出合理范围 [-10, 10]"
                    )

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def get_row(self, date: str) -> tuple[float, ...]:
        try:
            idx = self.dates.index(date)
        except ValueError as e:
            raise KeyError(f"日期不在序列中: {date}") from e
        return self.values[idx]


# ── 回归结果 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class RegressionResult:
    """OLS 回归结果。"""
    betas: tuple[float, ...]            # 因子 β
    factor_names: tuple[str, ...]       # β 对应的因子名
    alpha: float                        # 截距（日度 alpha）
    alpha_t: float                      # α 的 t 统计量
    r_squared: float                    # R²
    adj_r_squared: float                # Adjusted R²
    residuals: tuple[float, ...]        # 残差（每日）
    n_obs: int                          # 观测数
    n_factors: int                      # 因子数
    std_errors: tuple[float, ...]       # β 标准误
    t_stats: tuple[float, ...]          # β t 统计量
    p_values: tuple[float, ...]         # β p 值

    def __post_init__(self) -> None:
        if self.n_obs < self.n_factors + 2:
            raise DataError(
                f"观测数 ({self.n_obs}) 不足以估计 ({self.n_factors + 2} 个参数最少)"
            )
        if not (-1.0 <= self.r_squared <= 1.0):
            raise DataError(f"R²={self.r_squared} 超出 [0, 1]")


# ── 因子贡献 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class FactorContribution:
    """每日每个因子的贡献分解。

    contribution[f] = β[t] × return[f, t]   # 该因子在 t 日对组合收益的贡献
    """
    dates: tuple[str, ...]
    contributions: tuple[tuple[float, ...], ...]   # contributions[i][f] 是 i 日因子 f 的贡献
    factor_names: tuple[str, ...]
    specific_returns: tuple[float, ...]            # 残差（特异收益）
    predicted_returns: tuple[float, ...]           # 预测收益（β · f）
    actual_returns: tuple[float, ...]              # 实际收益

    def __post_init__(self) -> None:
        n = len(self.dates)
        if not (len(self.contributions) == n == len(self.specific_returns)
                == len(self.predicted_returns) == len(self.actual_returns)):
            raise ConfigurationError("所有长度必须一致")
        if self.contributions and len(self.factor_names) != len(self.contributions[0]):
            raise ConfigurationError("factor_names 与 contributions 列数不一致")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dates": list(self.dates),
            "factor_names": list(self.factor_names),
            "contributions": [list(c) for c in self.contributions],
            "specific_returns": list(self.specific_returns),
            "predicted_returns": list(self.predicted_returns),
            "actual_returns": list(self.actual_returns),
        }


# ── 归因结果（顶层）──────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class MultiFactorAttributionResult:
    """多因子归因完整结果。

    三层分解：
      total_active = factor_contribution_sum + alpha_contribution
      factor_contribution_sum = Σ_f Σ_t β_{f,t} × r_{f,t}
      alpha_contribution = Σ_t α_t  （残差）
    """
    start_date: str
    end_date: str
    factor_names: tuple[str, ...]
    # 累计
    cumulative_factor_contrib: dict[str, float]   # {factor: cum_beta × r}
    cumulative_alpha: float                       # 总 alpha 贡献
    cumulative_total_active: float                # 总超额收益
    # 序列
    cumulative_factor_series: tuple[tuple[float, ...], ...]  # 每日累计因子贡献
    daily_active_returns: tuple[float, ...]                  # 每日超额收益
    # 回归统计
    regression: RegressionResult | None = None
    # 序列对齐
    n_days: int = 0

    def __post_init__(self) -> None:
        if self.n_days < 0:
            raise ConfigurationError("n_days 必须 >= 0")
        for f in self.factor_names:
            if f not in self.cumulative_factor_contrib:
                raise ConfigurationError(f"factor {f!r} 缺失 cumulative 贡献")

    def total_return_decomposition(self) -> dict[str, float]:
        """总收益分解为因子贡献 + alpha。"""
        result = dict(self.cumulative_factor_contrib)
        result["alpha"] = self.cumulative_alpha
        result["total_active"] = self.cumulative_total_active
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "factor_names": list(self.factor_names),
            "cumulative_factor_contrib": dict(self.cumulative_factor_contrib),
            "cumulative_alpha": self.cumulative_alpha,
            "cumulative_total_active": self.cumulative_total_active,
            "n_days": self.n_days,
        }
