"""策略装配模型：把「策略」从单个函数升级为可组合对象。

对标 abu 的五组件装配（定性风格 + 买入 + 卖出 + 选股 + 资管 + 滑点），
但保持与现有 ``SignalFn`` 策略 100% 兼容 —— 老策略经
:mod:`quant.backtest.strategies.adapters` 适配后即可装配使用。

设计约束：
  - 全部为 frozen dataclass，可安全传参 / 做配置指纹
  - 不导入 registry，避免与策略模块产生循环依赖
  - 校验失败统一抛 ``ConfigurationError``（同时是 ValueError）
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from quant.exceptions import ConfigurationError

from ._base import _DecoratedStrategy
from .legacy import SignalFn

# Union type for both legacy and decorated strategies
StrategySignalFn = SignalFn | _DecoratedStrategy | Callable[[list[dict[str, float]], dict[str, Any] | None], list[int]]

#: 叠加层签名：接收 (bars, 原始买入信号, 参数) 并返回改写后的信号。
OverlayFn = Callable[[list[dict[str, float]], list[float], dict[str, Any] | None], list[float]]

#: 自适应签名：接收 (bars, 当根下标, 基础参数) 并返回**当根**应使用的参数。
#: 实现只能用 ``bars[:index+1]``，不得读取未来数据。
AdaptiveFn = Callable[[list[dict[str, float]], int, Mapping[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True)
class OverlaySpec:
    """叠加在买入信号上的后处理器（如 ATR 止损）。

    与 ``ExitSpec`` 的区别：``ExitSpec`` 是独立的卖出信号函数；叠加层需要
    看到原始买入信号才能改写它（对标 abu 的 ``make_ump_block_decision``
    在因子内部对交易做二次加工）。
    """

    name: str
    apply: OverlayFn
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigurationError("OverlaySpec.name 不能为空")
        if not callable(self.apply):
            raise ConfigurationError(f"OverlaySpec({self.name}).apply 必须可调用")


@dataclass(frozen=True)
class ExitSpec:
    """卖出因子：一个已注册的信号函数 + 参数。"""

    name: str
    signals: StrategySignalFn
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigurationError("ExitSpec.name 不能为空")
        if not callable(self.signals):
            raise ConfigurationError(f"ExitSpec({self.name}).signals 必须可调用")


@dataclass(frozen=True)
class EntrySpec:
    """买入因子：方向 + 买入信号，可携带只对本因子生效的专属卖出因子。"""

    name: str
    signals: StrategySignalFn
    params: Mapping[str, Any] = field(default_factory=dict)
    private_exits: tuple[ExitSpec, ...] = ()
    direction: float = 1.0        # 1.0 看涨（call）/ -1.0 看跌（put），对齐 abu 的方向混入
    weight: float = 1.0           # 多买入因子并行时的资金权重
    adaptive: AdaptiveFn | None = None   # 参数自适应（可选，逐 bar 生效）
    min_history: int = 60         # 自适应/信号最小历史长度，不足则不出信号
    #: 该买入因子专属的仓位策略；``None`` 时继承 ``StrategySpec.sizing``。
    #: 对标 abu —— 每个买入因子自带 ``position_class``，可各用各的定量方式。
    sizing: SizingSpec | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigurationError("EntrySpec.name 不能为空")
        if not callable(self.signals):
            raise ConfigurationError(f"EntrySpec({self.name}).signals 必须可调用")
        if self.direction not in (1.0, -1.0):
            raise ConfigurationError(
                f"EntrySpec({self.name}).direction 只能是 1.0 或 -1.0"
            )
        if self.weight <= 0:
            raise ConfigurationError(f"EntrySpec({self.name}).weight 必须为正")
        if self.adaptive is not None and not callable(self.adaptive):
            raise ConfigurationError(
                f"EntrySpec({self.name}).adaptive 必须可调用"
            )
        if self.min_history < 1:
            raise ConfigurationError("EntrySpec.min_history 必须 >= 1")
        if self.sizing is not None and not isinstance(self.sizing, SizingSpec):
            raise ConfigurationError(
                f"EntrySpec({self.name}).sizing 必须是 SizingSpec 或 None"
            )


@dataclass(frozen=True)
class SizingSpec:
    """资金仓位部件（对标 abu 的 position_class）。

    ``mode="fixed_fraction"``（默认）：每次开仓都用**初始资金**的固定比例，
    与历史盈亏无关。
    ``mode="equity_fraction"``：每次开仓用该买入因子**当前分到的现金**定量
    （赚了放大、亏了收缩），避免连续亏损后名义定量超过实际现金而被引擎以
    ``insufficient_cash`` 拒单——即 equity 感知定量。
    ``mode="vol_target"``：在 equity 的基础上再按**目标波动 / 近期已实现波动**
    缩放（只用历史 K 线，无前视），高波动自动缩量、低波动最多放大到
    ``max_scale``。
    """

    mode: str = "fixed_fraction"
    fraction: float = 1.0
    lot_size: int = 100
    #: 实际下单预算 = 定量基数 × fraction × cash_buffer。定量基数是
    #: fixed_fraction 的初始资金切片，或 equity_fraction 的当前现金。
    #: 引擎按**实际现金**校验，调低该值（如 0.8）可进一步留出现金缓冲。
    cash_buffer: float = 1.0
    #: vol_target 模式参数：目标日波动 / 回看窗口 / 缩放下下限。
    target_vol: float = 0.02
    vol_lookback: int = 20
    min_scale: float = 0.25
    max_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in ("fixed_fraction", "equity_fraction", "vol_target"):
            raise ConfigurationError(
                "SizingSpec.mode 只能是 'fixed_fraction' / 'equity_fraction' / "
                "'vol_target'"
            )
        if not 0 < self.fraction <= 1.0:
            raise ConfigurationError("SizingSpec.fraction 必须落在 (0, 1]")
        if self.lot_size <= 0:
            raise ConfigurationError("SizingSpec.lot_size 必须为正")
        if not 0 < self.cash_buffer <= 1.0:
            raise ConfigurationError("SizingSpec.cash_buffer 必须落在 (0, 1]")
        if self.target_vol <= 0:
            raise ConfigurationError("SizingSpec.target_vol 必须为正")
        if self.vol_lookback < 2:
            raise ConfigurationError("SizingSpec.vol_lookback 必须 >= 2")
        if not 0 < self.min_scale <= self.max_scale:
            raise ConfigurationError(
                "SizingSpec 需要 0 < min_scale <= max_scale"
            )


@dataclass(frozen=True)
class StrategySpec:
    """一条完整策略 = 风格 + 买入因子 + 卖出因子 + 可选选股/资管/滑点。"""

    name: str
    style: str
    entries: tuple[EntrySpec, ...]
    exits: tuple[ExitSpec, ...] = ()
    overlays: tuple[OverlaySpec, ...] = ()
    sizing: SizingSpec | None = None
    selection: Any = None
    slippage: Any = None
    cash: float = 1_000_000.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigurationError("StrategySpec.name 不能为空")
        if not self.style:
            raise ConfigurationError("StrategySpec.style 不能为空（trend/mean_reversion）")
        if not self.entries:
            raise ConfigurationError("StrategySpec 至少需要一个买入因子")
        if self.cash <= 0:
            raise ConfigurationError("StrategySpec.cash 必须为正")
        if not self.exits and not any(e.private_exits for e in self.entries):
            raise ConfigurationError(
                "StrategySpec 至少需要一个卖出因子（全局 exits 或买入因子的 private_exits）"
            )

    @property
    def exit_names(self) -> tuple[str, ...]:
        """全部卖出因子名（全局 + 专属），用于报告与归因。"""
        names = [e.name for e in self.exits]
        for entry in self.entries:
            names.extend(x.name for x in entry.private_exits)
        return tuple(names)

    def exits_for(self, entry_name: str) -> tuple[ExitSpec, ...]:
        """某买入因子实际生效的卖出因子集合（专属优先，全局叠加）。"""
        private: tuple[ExitSpec, ...] = ()
        for entry in self.entries:
            if entry.name == entry_name:
                private = entry.private_exits
                break
        return tuple(self.exits) + private
