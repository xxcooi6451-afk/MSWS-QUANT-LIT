import numpy as np
import pandas as pd

from quant.factors.mining.operators import OPERATORS, get_operator, mean_rev, mom, vol


class TestOperators:
    def test_momentum(self):
        prices = pd.Series([100, 101, 102, 103, 104, 105] * 10)
        result = mom(prices, n=5)
        assert isinstance(result, pd.Series)
        assert len(result.dropna()) > 0

    def test_mean_reversion(self):
        prices = pd.Series([100, 101, 99, 100, 101, 99] * 10)
        result = mean_rev(prices, n=5)
        assert isinstance(result, pd.Series)

    def test_volatility(self):
        prices = pd.Series(100 * np.exp(np.cumsum(np.random.randn(100) * 0.01)))
        result = vol(prices, n=20)
        assert isinstance(result, pd.Series)
        assert (result.dropna() >= 0).all()

    def test_registry(self):
        assert len(OPERATORS) == 6
        op = get_operator('momentum')
        assert op.name == 'momentum'
