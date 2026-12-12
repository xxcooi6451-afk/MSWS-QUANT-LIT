"""新注册 / 新原子策略最小契约：长度、值域、metadata。"""
from __future__ import annotations

import pytest

from quant.backtest.strategies.mean_reversion.keltner_revert import (
    signals as keltner_signals,
)
from quant.backtest.strategies.mean_reversion.rsi_reversal import (
    signals as rsi_reversal_signals,
)
from quant.backtest.strategies.mean_reversion.volume_climax_fade import (
    signals as climax_signals,
)
from quant.backtest.strategies.mean_reversion.zscore_revert import (
    signals as zscore_signals,
)
from quant.backtest.strategies.registry import STRATEGIES
from quant.backtest.strategies.risk.atr_stop import signals as atr_stop_signals
from quant.backtest.strategies.risk.chandelier_exit import (
    signals as chandelier_signals,
)
from quant.backtest.strategies.risk.regime_filter import signals as regime_signals
from quant.backtest.strategies.trend.atr_breakout import (
    signals as atr_breakout_signals,
)
from quant.backtest.strategies.trend.donchian_trend import (
    signals as donchian_signals,
)
from quant.backtest.strategies.trend.ema_ribbon import signals as ema_signals
from quant.backtest.strategies.trend.supertrend import signals as supertrend_signals
from quant.backtest.strategy import generate_signals, get_strategy_metadata


def _bars(n: int = 80):
    bars = []
    price = 100.0
    for i in range(n):
        price += (1 if i % 17 < 10 else -1) * (0.4 + (i % 5) * 0.05)
        bars.append({
            "date": f"2024-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}",
            "open": price - 0.2,
            "high": price + 0.8,
            "low": price - 0.8,
            "close": price,
            "volume": 1_000_000 + i * 10_000,
        })
    return bars


NEW_IDS = [
    "atr_breakout",
    "rsi_reversal",
    "atr_stop",
    "donchian_trend",
    "ema_ribbon",
    "supertrend",
    "zscore_revert",
    "keltner_revert",
    "volume_climax_fade",
    "chandelier_exit",
    "regime_filter",
]


@pytest.mark.parametrize("strategy_id", NEW_IDS)
def test_new_strategies_registered_and_callable(strategy_id):
    assert strategy_id in STRATEGIES
    bars = _bars()
    sig = generate_signals(bars, strategy_id, {})
    assert len(sig) == len(bars)
    assert all(isinstance(x, (int, float)) for x in sig)


def test_metadata_covers_registry():
    meta = get_strategy_metadata()
    assert set(meta) == set(STRATEGIES)
    for strategy_id in NEW_IDS:
        assert "name" in meta[strategy_id]


@pytest.mark.parametrize(
    "fn",
    [
        atr_breakout_signals,
        rsi_reversal_signals,
        atr_stop_signals,
        donchian_signals,
        ema_signals,
        supertrend_signals,
        zscore_signals,
        keltner_signals,
        climax_signals,
        chandelier_signals,
        regime_signals,
    ],
)
def test_short_series_safe(fn):
    assert fn(_bars(5), {}) == [0] * 5 or len(fn(_bars(5), {})) == 5
