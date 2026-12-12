import numpy as np
import pandas as pd

from quant.factors.mining.portfolio import (
    FactorDecomposer,
    ICIRWeightOptimizer,
    RiskModel,
)


class TestPortfolio:
    def test_pca_decomposition(self):
        np.random.seed(42)
        factors = np.random.randn(100, 10)
        df = pd.DataFrame(factors, columns=[f'f{i}' for i in range(10)])
        decomp = FactorDecomposer(n_components=3, method='pca')
        decomp.fit(df)
        transformed = decomp.transform(df)
        assert transformed.shape == (100, 3)

    def test_optimizer(self):
        np.random.seed(42)
        n = 10
        assets = [f's{i}' for i in range(n)]
        expected = pd.Series(np.random.randn(n) * 0.001, index=assets)

        risk_model = RiskModel(
            factor_names=['mkt'],
            factor_cov=pd.DataFrame([[0.01**2]], index=['mkt'], columns=['mkt']),
            specific_risk=pd.Series(0.02**2, index=assets),
            factor_exposure=pd.DataFrame(np.ones((n,1)), index=assets, columns=['mkt']),
            date=pd.Timestamp('2024-01-01')
        )

        opt = ICIRWeightOptimizer(max_weight=0.1, min_weight=-0.1)
        result = opt.optimize(expected, risk_model)
        assert len(result.weights) == n
        assert abs(result.weights.sum() - 1.0) < 1e-6
