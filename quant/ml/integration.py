"""Production portfolio-engine integration for ML selection strategies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from quant.exceptions import ConfigurationError
from quant.portfolio.engine import PortfolioEngine

if TYPE_CHECKING:
    from quant.context import BacktestContext
    from quant.portfolio.engine import PortfolioResult

    from .strategy import MLSelectionStrategy


def _validate_price_calendar(
    context: BacktestContext,
    prices: pd.DataFrame,
    as_of: str | None,
) -> None:
    """Ensure position lists cannot be applied to a different bar calendar."""
    data = context.data if isinstance(context.data, dict) else {}
    bars_map = data.get("bars")
    if not isinstance(bars_map, dict):
        return

    price_index = prices.index
    if as_of is not None:
        price_index = price_index[price_index <= pd.Timestamp(as_of)]
    expected = tuple(pd.Timestamp(date).date() for date in price_index)
    for security_id, bars in bars_map.items():
        actual = tuple(pd.Timestamp(bar["date"]).date() for bar in bars)
        if actual != expected:
            raise ConfigurationError(f"prices 日期序列与 bars[{security_id}] 不一致")


def _validate_panel_calendar(
    context: BacktestContext,
    panel: dict[str, pd.DataFrame],
    prices: pd.DataFrame,
    as_of: str | None,
) -> None:
    """Ensure panel['close'] calendar matches the execution calendar (prices/bars).

    The ML strategy uses panel['close'] for label generation. If its calendar
    differs from the execution calendar (prices/bars), labels will be
    misaligned with the target positions, causing silent errors.
    """
    data = context.data if isinstance(context.data, dict) else {}
    bars_map = data.get("bars")
    if not isinstance(bars_map, dict):
        return
    if "close" not in panel:
        return  # validated elsewhere

    # Build expected calendar from prices (execution calendar)
    price_index = prices.index
    if as_of is not None:
        price_index = price_index[price_index <= pd.Timestamp(as_of)]
    expected = tuple(pd.Timestamp(date).date() for date in price_index)

    panel_close = panel["close"]
    panel_index = panel_close.index
    if as_of is not None:
        panel_index = panel_index[panel_index <= pd.Timestamp(as_of)]
    actual = tuple(pd.Timestamp(date).date() for date in panel_index)

    if actual != expected:
        raise ConfigurationError(
            "panel['close'] 日期序列与执行日历(prices/bars) 不一致"
        )


def run_ml_backtest(
    strategy: MLSelectionStrategy,
    *,
    context: BacktestContext,
    universe: list[str],
    panel: dict[str, pd.DataFrame],
    prices: pd.DataFrame,
    as_of: str | None = None,
    **engine_config: Any,
) -> PortfolioResult:
    """Generate ML targets and execute them with the production portfolio engine.

    ``context.data['bars']`` supplies the execution calendar. Engine options
    such as ``max_position_pct``, ``risk_chain`` and ``ledger`` are forwarded
    unchanged; target alignment, execution timing and risk enforcement remain
    owned by :class:`PortfolioEngine`. When ``as_of`` is set, the context bars
    must already end at the same date. ML targets are already sized by the
    strategy, so the engine's soft position cap defaults to 1.0; callers can
    pass a stricter ``max_position_pct`` explicitly.
    """
    _validate_price_calendar(context, prices, as_of)
    _validate_panel_calendar(context, panel, prices, as_of)
    engine_config.setdefault("max_position_pct", 1.0)
    strategy_config = strategy.build_strategy_config(
        universe,
        panel,
        prices,
        as_of=as_of,
        **engine_config,
    )
    return PortfolioEngine().run(context=context, strategy_config=strategy_config)


__all__ = ["run_ml_backtest"]
