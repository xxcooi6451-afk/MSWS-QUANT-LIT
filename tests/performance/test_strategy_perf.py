"""策略性能基线（确保新增策略不拖慢整体）。"""
import importlib
import math
import time

import pytest


def _make_bars(n: int = 500):
    """制造 500 天 K 线。"""
    return [
        {
            "date": f"2023-{i // 30 + 1:02d}-{i % 30 + 1:02d}",
            "close": 100 + math.sin(i / 20) * 10 + i * 0.1,
            "open": 100 + math.sin(i / 20) * 10,
            "high": 100 + math.sin(i / 20) * 10 + 1,
            "low": 100 + math.sin(i / 20) * 10 - 1,
            "volume": 1000000,
        }
        for i in range(n)
    ]


STRATEGIES = [
    ("dual_ma",      "quant.backtest.strategies.trend.dual_ma"),
    ("macd_zero",    "quant.backtest.strategies.trend.macd_zero_axis"),
    ("breakout",     "quant.backtest.strategies.trend.breakout"),
    ("turtle",       "quant.backtest.strategies.trend.turtle"),
    ("boll_squeeze", "quant.backtest.strategies.mean_reversion.boll_squeeze"),
]


@pytest.mark.parametrize("strategy_id,module_path", STRATEGIES)
def test_strategy_performance_baseline(strategy_id, module_path):
    """每个策略处理 500 天 K 线应在 0.5s 内完成。"""
    mod = importlib.import_module(module_path)
    fn = mod.signals

    bars = _make_bars(500)
    t0 = time.perf_counter()
    sig = fn(bars, mod.DEFAULT_PARAMS)
    elapsed = time.perf_counter() - t0

    assert len(sig) == 500
    assert elapsed < 0.5, f"{strategy_id} 耗时 {elapsed:.3f}s 超阈值 0.5s"
