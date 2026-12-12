"""B2-c：因子挖掘基础算子库（纯库函数，零网络）。

提供 6 类派生算子：动量 / 均值回归 / 波动率 / 量价相关 / 趋势强度 / 反转。
每个算子接受 prices/volumes 序列，输出因子信号 pd.Series。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Union

import pandas as pd

# ─── 类型别名 ────────────────────────────────────────────────────────────────
# 算子函数签名：支持两种签名
# 1. prices, *, n -> pd.Series (mom, mean_rev, vol, ts_score, reversal)
# 2. prices, volumes, *, n -> pd.Series (vp_corr)
# 使用宽松的 Callable 类型，避免 Protocol 兼容性问题
from typing import Callable

FactorSeriesFn = Callable[..., pd.Series]
PanelFactorFn = Callable[[pd.DataFrame, pd.DataFrame | None], pd.DataFrame]


# ─── 基础算子定义 ─────────────────────────────────────────────────────────────

def mom(prices: pd.Series, *, n: int = 20) -> pd.Series:
    """动量因子：n 日收益率 = close_t / close_{t-n} - 1"""
    return prices / prices.shift(n) - 1.0


def mean_rev(prices: pd.Series, *, n: int = 20) -> pd.Series:
    """均值回归因子：(close - rolling_mean) / rolling_std"""
    rolling_mean = prices.rolling(window=n, min_periods=n).mean()
    rolling_std = prices.rolling(window=n, min_periods=n).std()
    # Guard: rolling_std can be 0 for constant-price windows (all-identical values).
    # replace(0.0, np.nan) on a Series replaces the scalar 0.0 key only,
    # but a Series value of 0.0 still causes div-by-zero → inf. Use fillna(1.0)
    # first (so denom is never 0), then replace 0.0 values with nan.
    denom = rolling_std.fillna(1.0)
    denom = denom.replace(0.0, float("nan"))
    return (prices - rolling_mean) / denom


def vol(prices: pd.Series, *, n: int = 20) -> pd.Series:
    """波动率因子：日收益率 rolling(n) std"""
    ret = prices.pct_change()
    return ret.rolling(window=n, min_periods=n).std()


def vp_corr(prices: pd.Series, volumes: pd.Series, *, n: int = 20) -> pd.Series:
    """量价相关因子：close 与 volume 的滚动 Spearman 相关系数"""
    return prices.rolling(window=n, min_periods=n).corr(volumes)


def ts_score(prices: pd.Series, *, n: int = 20) -> pd.Series:
    """趋势强度因子：(close - rolling_min) / (rolling_max - rolling_min)"""
    roll_min = prices.rolling(window=n, min_periods=n).min()
    roll_max = prices.rolling(window=n, min_periods=n).max()
    denom = roll_max - roll_min
    return denom.replace(0.0, float("nan")).pipe(
        lambda d: (prices - roll_min) / d
    )


def reversal(prices: pd.Series, *, n: int = 20) -> pd.Series:
    """反转因子：-n 日收益率（负动量）"""
    return -prices.pct_change(n)


# ─── 算子注册 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class OperatorSpec:
    """因子算子声明式条目。

    Parameters
    ----------
    name : str
        算子英文标识（如 "momentum"）。
    family : str
        算子族（"momentum" | "mean_reversion" | "volatility" | "volume" | "trend" | "reversal"）。
    fn : FactorSeriesFn
        纯函数，输入 prices（或 volumes），输出因子序列。
    default_n : int
        默认窗口期。
    n_range : tuple[int, int]
        窗口期探索范围 [min, max]（包含）。
    need_volume : bool
        算子是否需要 volume 参数（vp_corr 需要）。
    """
    name: str
    family: Literal[
        "momentum",
        "mean_reversion",
        "volatility",
        "volume",
        "trend",
        "reversal",
        "template",
        "dsl",
    ]
    fn: FactorSeriesFn | None = None
    default_n: int = 1
    n_range: tuple[int, int] = (1, 1)
    need_volume: bool = False
    panel_apply: PanelFactorFn | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def apply(
        self, prices: pd.Series | pd.DataFrame, volumes: pd.Series | pd.DataFrame | None = None
    ) -> pd.Series | pd.DataFrame:
        """对 prices（+ 可选 volumes）执行算子，返回因子序列。"""
        if self.panel_apply is not None:
            return self.panel_apply(prices, volumes)
        if self.fn is None:
            raise ValueError(f"OperatorSpec('{self.name}') has no fn/panel_apply")
        if self.need_volume:
            if volumes is None:
                raise ValueError(f"OperatorSpec('{self.name}') 需要 volumes 参数")
            return self.fn(prices, volumes=volumes, n=self.default_n)
        return self.fn(prices, n=self.default_n)


# 预注册算子库
OPERATORS: tuple[OperatorSpec, ...] = (
    OperatorSpec(
        name="momentum",
        family="momentum",
        fn=mom,
        default_n=20,
        n_range=(5, 120),
    ),
    OperatorSpec(
        name="mean_reversion",
        family="mean_reversion",
        fn=mean_rev,
        default_n=20,
        n_range=(5, 60),
    ),
    OperatorSpec(
        name="volatility",
        family="volatility",
        fn=vol,
        default_n=20,
        n_range=(5, 60),
    ),
    OperatorSpec(
        name="vp_corr",
        family="volume",
        fn=vp_corr,
        default_n=20,
        n_range=(10, 60),
        need_volume=True,
    ),
    OperatorSpec(
        name="ts_score",
        family="trend",
        fn=ts_score,
        default_n=20,
        n_range=(10, 60),
    ),
    OperatorSpec(
        name="reversal",
        family="reversal",
        fn=reversal,
        default_n=20,
        n_range=(5, 60),
    ),
)

# 名称索引
OPERATORS_BY_NAME: dict[str, OperatorSpec] = {op.name: op for op in OPERATORS}


def get_operator(name: str) -> OperatorSpec:
    """按名称取算子；未登记抛 KeyError。"""
    if name not in OPERATORS_BY_NAME:
        raise KeyError(f"未登记的算子: {name!r}，可选: {list(OPERATORS_BY_NAME)}")
    return OPERATORS_BY_NAME[name]
