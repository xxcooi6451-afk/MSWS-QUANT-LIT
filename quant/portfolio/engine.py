"""A3 组合引擎兼容入口：多标的 TargetPosition 驱动。

口径见 docs/superpowers/specs/2026-09-14-a3-portfolio-engine-design.md：
- 目标持仓股数驱动，共享单一资金池；
- 复用 A2 执行时点目录（next_open/next_close/same_close）；
- 同 bar 多买单按 sorted(sids) 确定性顺序，现金不足整笔作废；
- 可选共享 Ledger 接线（成交入账 + 每 bar 收盘 mark_to_market）。

Round 12 结构治理后，本模块只保留兼容入口和编排职责：
- engine_config：输入/策略/资金/风控校验与不可变执行配置；
- engine_execution：目标差值、订单撮合、T+1、涨跌停、成本与账本状态机；
- engine_summary：NAV、指标与结果装配；
- engine_types：公共 dataclass。
"""

from typing import Any, Final

from .engine_config import (
    DEFAULT_MAX_POSITION_PCT as _DEFAULT_MAX_POSITION_PCT,
)
from .engine_config import (
    build_execution_setup,
)
from .engine_execution import PortfolioExecution
from .engine_summary import build_result
from .engine_types import ExecutionSetup, PortfolioResult

DEFAULT_MAX_POSITION_PCT: Final[float] = _DEFAULT_MAX_POSITION_PCT

__all__ = [
    "DEFAULT_MAX_POSITION_PCT",
    "ExecutionSetup",
    "PortfolioEngine",
    "PortfolioResult",
]


class PortfolioEngine:
    """多标的 TargetPosition 组合引擎。context.data['bars'] 为 {sid: [bar,...]}。"""

    engine_version = "portfolio_engine-0.1"

    def run(self, *, context: Any, strategy_config: dict[str, Any]) -> "PortfolioResult":
        setup = build_execution_setup(context, strategy_config)
        execution = PortfolioExecution(setup).execute()
        return build_result(context, self.engine_version, execution)
