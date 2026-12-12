import numpy as np
import pandas as pd

from quant.factors_zoo.base import rank, scale, ts_corr, ts_mean, ts_rank


class TestFactorZoo:
    def test_ts_rank(self):
        df = pd.DataFrame({'A': [1, 3, 2, 5, 4], 'B': [5, 2, 3, 1, 4]})
        result = ts_rank(df, 3)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == df.shape

    def test_ts_mean(self):
        df = pd.DataFrame({'A': [1.0, 2.0, 3.0, 4.0, 5.0], 'B': [2.0, 3.0, 4.0, 5.0, 6.0]})
        result = ts_mean(df, 3)
        assert isinstance(result, pd.DataFrame)

    def test_ts_corr(self):
        df1 = pd.DataFrame({'A': np.random.randn(50), 'B': np.random.randn(50)})
        df2 = df1 * 0.5 + np.random.randn(50, 2) * 0.1
        result = ts_corr(df1, df2, 20)
        assert isinstance(result, pd.DataFrame)

    def test_rank(self):
        df = pd.DataFrame({'A': [10, 30, 20, 50, 40], 'B': [5, 15, 10, 25, 20]})
        r = rank(df)
        assert (r >= 0).all().all() and (r <= 1).all().all()
        # rank 是逐行百分位排名：2列时，排名为 0.5 和 1.0，和为 1.5
        row_sums = r.sum(axis=1, skipna=True)
        np.testing.assert_allclose(row_sums.dropna(), 1.5, rtol=1e-10)

    def test_scale(self):
        df = pd.DataFrame({'A': [10, 30, 20, 50, 40], 'B': [5, 15, 10, 25, 20]})
        s = scale(df, a=1.0)
        row_abs_sums = s.abs().sum(axis=1, skipna=True)
        np.testing.assert_allclose(row_abs_sums.dropna(), 1.0, rtol=1e-10)

        s2 = scale(df, a=2.0)
        row_abs_sums2 = s2.abs().sum(axis=1, skipna=True)
        np.testing.assert_allclose(row_abs_sums2.dropna(), 2.0, rtol=1e-10)
