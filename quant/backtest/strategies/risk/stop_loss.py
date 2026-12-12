"""风控层：止损、止盈、最大回撤熔断。

本模块为风控过滤器：在已有信号基础上叠加风控规则。
不改信号方向，只过滤掉违反风控的交易。

用法：
    raw_signals = primary_strategy.signals(bars, params)
    safe_signals = apply_stop_loss(bars, raw_signals, params)

规则（按优先级）：
  1. 最大回撤熔断：组合累计回撤超过 Z% → 全部清仓
  2. 固定止损：亏损超过 X% → 强制平仓
  3. 跟踪止损：从持仓后最高价回撤超过 Y% → 平仓
  4. 止盈：盈利超过 W% → 平仓（保守：全平）
  5. 原始信号
"""
from __future__ import annotations

from typing import Any, TypedDict

from .._base import StrategyMetadata, make_default_metadata


class StopLossParams(TypedDict, total=False):
    fixed_stop_pct: float       # 固定止损比例（0.05 = 5%）
    trailing_stop_pct: float    # 跟踪止损比例（0.10 = 10%）
    max_drawdown_pct: float     # 最大回撤熔断（0.20 = 20%）
    profit_take_pct: float      # 止盈比例（0.20 = 20%）


DEFAULT_PARAMS = {
    "fixed_stop_pct": 0.05,
    "trailing_stop_pct": 0.10,
    "max_drawdown_pct": 0.20,
    "profit_take_pct": 0.20,
}
METADATA: StrategyMetadata = make_default_metadata(
    category="risk",
    name="风控层（止损/仓位）",
    name_en="Risk Management Layer",
    description="固定止损 + 跟踪止损 + 最大回撤熔断 + 止盈",
    suitable=["所有策略的标配风控"],
    avoid=[],
    risk_level="low",
)


def apply_stop_loss(bars: list[dict[str, float]],
                    signals_in: list[int],
                    params: dict[str, Any] | None = None) -> list[int]:
    """对原始信号叠加风控过滤。

    Args:
        bars: K 线列表（每条需含 close）
        signals_in: 原始信号（1=买入, -1=卖出, 0=持有）
        params: 风控参数

    Returns:
        经过风控过滤后的信号

    Raises:
        ValueError: bars 与 signals 长度不一致
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    fixed_stop = float(p["fixed_stop_pct"])
    trailing_stop = float(p["trailing_stop_pct"])
    max_dd = float(p["max_drawdown_pct"])
    profit_take = float(p["profit_take_pct"])

    n = len(bars)
    if n != len(signals_in):
        raise ValueError(
            f"bars 和 signals 长度不一致（{n} vs {len(signals_in)}）"
        )

    out: list[int] = list(signals_in)
    position_open = False
    entry_price = 0.0
    peak_price = 0.0
    equity_peak = 1.0
    equity_current = 1.0

    for i in range(n):
        bar = bars[i]
        close = bar["close"]
        sig = signals_in[i]

        if not position_open:
            if sig == 1:
                out[i] = 1
                position_open = True
                entry_price = close
                peak_price = close
            continue

        # 持仓中：更新极值
        peak_price = max(peak_price, close)
        equity_current = close / entry_price if entry_price > 0 else 1.0
        equity_peak = max(equity_peak, equity_current)
        drawdown = (
            (equity_peak - equity_current) / equity_peak
            if equity_peak > 0 else 0.0
        )

        # 风控触发优先级
        if drawdown > max_dd or (entry_price - close) / entry_price > fixed_stop or (peak_price - close) / peak_price > trailing_stop or (close - entry_price) / entry_price > profit_take or sig == -1:
            out[i] = -1
            position_open = False
        else:
            out[i] = 0

    return out


def signals(bars: list[dict[str, float]], params: dict[str, Any] | None = None) -> list[int]:
    """Apply stop-loss rules to raw signals supplied through ``params['signals']``."""
    effective_params = {**DEFAULT_PARAMS, **(params or {})}
    raw_signals = effective_params.get("signals", [0] * len(bars))
    return apply_stop_loss(bars, [int(signal) for signal in raw_signals], effective_params)


signals.METADATA = METADATA  # type: ignore[attr-defined]
