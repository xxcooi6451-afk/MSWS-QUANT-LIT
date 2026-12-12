import numpy as np
import pandas as pd

from quant.factors.mining.ic_evaluator import ICReport, evaluate_batch, evaluate_factor


class TestICEvaluator:
    def test_report_creation(self):
        report = ICReport(factor_name='test', ic_mean=0.05, icir=2.5, summary='优秀')
        assert report.factor_name == 'test'

    def test_evaluate_series(self):
        np.random.seed(42)
        n = 100
        factor = pd.Series(np.random.randn(n) * 0.01)
        returns = factor * 0.5 + np.random.randn(n) * 0.005
        report = evaluate_factor(factor, returns)
        assert report.n_periods > 0
        assert report.ic_mean > 0

    def test_evaluate_batch(self):
        np.random.seed(42)
        n = 100
        returns = pd.Series(np.random.randn(n) * 0.01)
        factors = {
            'f1': pd.Series(returns * 0.5 + np.random.randn(n) * 0.005),
            'f2': pd.Series(np.random.randn(n) * 0.01)
        }
        reports = evaluate_batch(factors, returns)
        assert len(reports) == 2
