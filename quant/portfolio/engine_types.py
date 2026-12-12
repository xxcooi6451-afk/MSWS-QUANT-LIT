"""Shared result and execution-setup types for the portfolio engine."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PortfolioResult:
    """组合回测结果（字段形状对齐 engine_v2.BacktestResult，trades 增 security_id）。"""

    run_id: str
    engine_version: str
    nav: tuple[dict[str, Any], ...]
    trades: tuple[dict[str, Any], ...]
    cancelled: tuple[dict[str, Any], ...]
    metrics: dict[str, Any]


@dataclass(frozen=True)
class ExecutionSetup:
    """Validated inputs and immutable policies for one portfolio execution."""

    context: Any
    strategy_config: dict[str, Any]
    bars_map: dict[str, list[dict[str, Any]]]
    targets: dict[str, list[int]]
    sids: tuple[str, ...]
    dates: tuple[str, ...]
    bar_count: int
    cash0: float
    ledger: Any
    timing_spec: Any
    price_field: str
    fill_suffix: str
    same_bar_fill: bool
    cost_policy: Any
    slippage_rate: float
    slippage_config: Any
    max_wait_bars: int
    price_limit_policy: Any
    max_order_value_pct: float
    max_position_pct: float
    risk_chain: Any
    # 阶段 0/1：因子归属（单因子装配时由 spec 写入；缺省不影响既有行为）
    entry_factor: str | None = None
    exit_factor: str | None = None
    # 逐 bar 因子归属：{sid: [{entry_factor?, exit_factor?}, ...]}，可选
    factor_map: dict[str, list[dict[str, str | None]]] | None = None
