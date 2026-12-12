import numpy as np

from quant.backtest.strategy import StrategyEngine


class TestStrategyEngine:
    def test_strategies_exist(self):
        engine = StrategyEngine()
        strategies = engine.list_strategies()
        assert 'ma_cross' in strategies
        assert 'rsi' in strategies
        assert 'macd' in strategies

    def test_generate_ma_cross(self):
        engine = StrategyEngine()
        bars = [{'close': 100 + i + np.sin(i/5)*2} for i in range(100)]
        signals = engine.generate(bars, 'ma_cross', {'short': 5, 'long': 20})
        assert len(signals) == 100
        assert all(s in [-1, 0, 1] for s in signals)
