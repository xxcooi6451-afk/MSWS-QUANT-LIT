"""Unified strategy registry for the backtest strategy engine."""
from __future__ import annotations

from typing import Any, Callable, Union

from .derivatives.basis import signals as signals_basis
from .derivatives.calendar_spread import signals as signals_calendar_spread
from .derivatives.vol_arbitrage import signals as signals_vol_arbitrage
from .event_driven.tdx_conversion_multi import signals as signals_tdx_conversion_multi
from .legacy import (
    SignalFn,
    signals_boll,
    signals_kdj,
    signals_ma_cross,
    signals_macd,
    signals_rsi,
)
from ._base import _DecoratedStrategy
from .mean_reversion.boll_squeeze import signals as signals_boll_squeeze
from .mean_reversion.keltner_revert import signals as signals_keltner_revert
from .mean_reversion.pe_band import signals as signals_pe_band
from .mean_reversion.rsi_oversold import signals as signals_rsi_oversold
from .mean_reversion.rsi_reversal import signals as signals_rsi_reversal
from .mean_reversion.volume_climax_fade import signals as signals_volume_climax_fade
from .mean_reversion.zscore_revert import signals as signals_zscore_revert
from .risk.atr_stop import signals as signals_atr_stop
from .risk.chandelier_exit import signals as signals_chandelier_exit
from .risk.position_sizing import signals as signals_position_sizing
from .risk.regime_filter import signals as signals_regime_filter
from .risk.stop_loss import signals as signals_stop_loss
from .risk.time_stop import signals as signals_time_stop
from .risk.trailing_take_profit import signals as signals_trailing_take_profit
from .risk.volatility_stop import signals as signals_volatility_stop
from .trend.atr_breakout import signals as signals_atr_breakout
from .trend.breakout import signals as signals_breakout
from .trend.donchian_trend import signals as signals_donchian_trend
from .trend.dual_ma import signals as signals_dual_ma
from .trend.ema_ribbon import signals as signals_ema_ribbon
from .trend.macd_zero_axis import signals as signals_macd_zero
from .trend.supertrend import signals as signals_supertrend
from .trend.turtle import signals as signals_turtle

# Type that encompasses both legacy signals and new decorated strategies
StrategyCallable = Union[SignalFn, _DecoratedStrategy, Callable[[list[dict[str, float]], dict[str, Any] | None], list[int]]]

STRATEGIES: dict[str, StrategyCallable] = {
    # Trend
    "ma_cross": signals_ma_cross,
    "macd": signals_macd,
    "rsi": signals_rsi,
    "kdj": signals_kdj,
    "boll": signals_boll,
    "dual_ma": signals_dual_ma,
    "macd_zero": signals_macd_zero,
    "breakout": signals_breakout,
    "turtle": signals_turtle,
    "donchian_trend": signals_donchian_trend,
    "ema_ribbon": signals_ema_ribbon,
    "supertrend": signals_supertrend,
    "atr_breakout": signals_atr_breakout,
    # Mean reversion
    "boll_squeeze": signals_boll_squeeze,
    "rsi_oversold": signals_rsi_oversold,
    "rsi_reversal": signals_rsi_reversal,
    "pe_band": signals_pe_band,
    "zscore_revert": signals_zscore_revert,
    "keltner_revert": signals_keltner_revert,
    "volume_climax_fade": signals_volume_climax_fade,
    # Risk overlays
    "atr_stop": signals_atr_stop,
    "stop_loss": signals_stop_loss,
    "position_sizing": signals_position_sizing,
    "volatility_stop": signals_volatility_stop,
    "time_stop": signals_time_stop,
    "trailing_take_profit": signals_trailing_take_profit,
    "chandelier_exit": signals_chandelier_exit,
    "regime_filter": signals_regime_filter,
    # Derivatives
    "vol_arbitrage": signals_vol_arbitrage,
    "basis": signals_basis,
    "calendar_spread": signals_calendar_spread,
    # A-share conversion (Tongdaxin multi-signal subset)
    "tdx_conversion_multi": signals_tdx_conversion_multi,
}

__all__ = ["STRATEGIES", "SignalFn", "strategy_metadata"]


def strategy_metadata() -> dict[str, dict[str, Any]]:
    """Collect metadata from the functions registered in ``STRATEGIES``."""
    metadata: dict[str, dict[str, Any]] = {}
    for strategy_id, signal_fn in STRATEGIES.items():
        item = getattr(signal_fn, "METADATA", None)
        metadata[strategy_id] = dict(item) if isinstance(item, dict) else {"name": strategy_id}
    return metadata
