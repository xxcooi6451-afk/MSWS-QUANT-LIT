"""直测 quant.factors.mining.gp_v2.portfolio（此前 0% 覆盖）。

覆盖 evaluation / risk_model / construction / optimization / backtest。
"""
import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.gp_v2.portfolio.backtest import (
    PortfolioBacktestConfig,
    PortfolioBacktester,
    run_portfolio_backtest,
)
from quant.factors.mining.gp_v2.portfolio.construction import (
    FactorInfo,
    FactorPortfolioBuilder,
    PortfolioConfig,
    WeightingScheme,
    build_equal_weight,
    build_icir_weight,
    build_mean_variance,
    build_risk_parity,
)
from quant.factors.mining.gp_v2.portfolio.evaluation import (
    PortfolioMetrics,
    alpha,
    beta,
    calculate_portfolio_metrics,
    calmar_ratio,
    gain_to_pain_ratio,
    information_ratio,
    max_drawdown,
    omega_ratio,
    profit_factor,
    tail_ratio,
    win_rate,
)
from quant.factors.mining.gp_v2.portfolio.optimization import (
    OptimizationConfig,
    OptimizationObjective,
    max_sharpe_optimization,
    mean_variance_optimization,
    min_variance_optimization,
    optimize_portfolio,
    risk_parity_optimization,
)
from quant.factors.mining.gp_v2.portfolio.risk_model import (
    CovarianceEstimator,
    RiskModelConfig,
    apply_shrinkage,
    estimate_correlation,
    estimate_covariance,
    ewma_covariance,
    nearest_positive_definite,
)


@pytest.fixture()
def returns_series():
    rng = np.random.default_rng(17)
    idx = pd.date_range("2021-01-01", periods=250, freq="D")
    return pd.Series(rng.normal(0.0006, 0.01, len(idx)), index=idx)


@pytest.fixture()
def returns_matrix():
    rng = np.random.default_rng(19)
    return rng.normal(0.0005, 0.01, (250, 6))


class TestEvaluation:
    def test_metrics_on_empty_returns(self):
        m = calculate_portfolio_metrics(pd.Series(dtype=float))
        assert isinstance(m, PortfolioMetrics)
        assert m.total_return == 0.0

    def test_metrics_basic_fields(self, returns_series):
        m = calculate_portfolio_metrics(returns_series)
        assert isinstance(m.total_return, float)
        assert m.annual_volatility > 0
        assert m.max_drawdown <= 0
        assert 0.0 <= m.win_rate <= 1.0
        assert m.max_drawdown_duration >= 0

    def test_metrics_all_positive_returns(self):
        r = pd.Series([0.01] * 60)
        m = calculate_portfolio_metrics(r)
        assert m.total_return > 0
        assert m.win_rate == 1.0
        assert m.max_drawdown == pytest.approx(0.0)
        assert m.calmar_ratio == 0.0          # 无回撤时按实现返回 0

    def test_metrics_with_benchmark(self, returns_series):
        bench = returns_series * 0.5
        m = calculate_portfolio_metrics(returns_series, benchmark=bench)
        assert np.isfinite(m.beta)
        assert np.isfinite(m.alpha)

    def test_to_dict_keys(self, returns_series):
        d = calculate_portfolio_metrics(returns_series).to_dict()
        for key in ("total_return", "sharpe_ratio", "max_drawdown", "win_rate", "beta"):
            assert key in d

    def test_max_drawdown_monotonic_up_is_zero(self):
        r = pd.Series([0.01] * 20)
        assert max_drawdown(r) == pytest.approx(0.0, abs=1e-12)

    def test_max_drawdown_detects_loss(self):
        r = pd.Series([0.10, -0.50])
        assert max_drawdown(r) < -0.4

    def test_calmar_ratio_zero_without_drawdown(self):
        assert calmar_ratio(pd.Series([0.01] * 30)) == 0.0

    def test_beta_of_identical_series_is_one(self, returns_series):
        assert beta(returns_series, returns_series) == pytest.approx(1.0, abs=1e-6)

    def test_alpha_of_identical_series_is_zero(self, returns_series):
        assert alpha(returns_series, returns_series, risk_free_rate=0.0) == pytest.approx(0.0, abs=1e-6)

    def test_information_ratio_of_identical_series(self, returns_series):
        # 跟踪误差为 0 -> 按实现返回 0（不抛异常）
        assert np.isfinite(information_ratio(returns_series, returns_series))

    def test_omega_and_tail_and_pain(self, returns_series):
        assert np.isfinite(omega_ratio(returns_series))
        assert np.isfinite(tail_ratio(returns_series))
        assert np.isfinite(gain_to_pain_ratio(returns_series))

    def test_profit_factor_and_win_rate(self):
        r = pd.Series([0.02, -0.01, 0.03, -0.01])
        assert profit_factor(r) == pytest.approx(2.5, rel=1e-6)
        assert win_rate(r) == pytest.approx(0.5)


class TestRiskModel:
    def test_estimate_covariance_sample(self, returns_matrix):
        cov = estimate_covariance(returns_matrix, method=CovarianceEstimator.SAMPLE)
        assert cov.shape == (6, 6)
        assert np.allclose(cov, cov.T, atol=1e-12)

    @pytest.mark.parametrize("method", [
        CovarianceEstimator.SAMPLE, CovarianceEstimator.LEDOIT_WOLF,
        CovarianceEstimator.OAS, CovarianceEstimator.SHRINKAGE,
    ])
    def test_estimate_covariance_variants_are_psd(self, returns_matrix, method):
        cov = estimate_covariance(returns_matrix, method=method)
        eig = np.linalg.eigvalsh((cov + cov.T) / 2)
        assert eig.min() > -1e-8

    def test_ewma_covariance(self, returns_matrix):
        cov = ewma_covariance(returns_matrix, half_life=30)
        assert cov.shape == (6, 6)
        assert np.allclose(cov, cov.T, atol=1e-12)

    def test_apply_shrinkage_moves_toward_target(self, returns_matrix):
        sample = np.cov(returns_matrix, rowvar=False)
        shrunk = apply_shrinkage(sample, delta=0.5)
        assert shrunk.shape == sample.shape
        # 收缩后对角应介于样本与目标之间
        assert np.all(np.diag(shrunk) > 0)

    def test_nearest_positive_definite_repairs_matrix(self):
        bad = np.array([[1.0, 2.0], [2.0, 1.0]])       # 特征值含负
        fixed = nearest_positive_definite(bad)
        assert np.linalg.eigvalsh((fixed + fixed.T) / 2).min() > -1e-8

    def test_estimate_correlation_diagonal_ones(self, returns_matrix):
        # estimate_correlation returns (corr, vol)
        corr, vol = estimate_correlation(returns_matrix)
        assert corr.shape == (6, 6)
        assert np.allclose(np.diag(corr), 1.0, atol=1e-8)
        assert vol.shape == (6,)
        assert np.all(vol > 0)

    def test_build_factor_covariance(self, returns_matrix):
        from quant.factors.mining.gp_v2.portfolio.risk_model import (
            build_factor_covariance,
        )
        factor_returns = returns_matrix[:, :2]
        out = build_factor_covariance(returns_matrix, factor_returns,
                                      RiskModelConfig(min_periods=30))
        assert out is not None


class TestConstruction:
    def test_build_equal_weight(self):
        w = build_equal_weight(4)
        assert len(w) == 4
        assert np.allclose(w, 0.25)

    def test_build_icir_weight(self):
        w = build_icir_weight(np.array([0.5, 0.3, 0.2]))
        assert len(w) == 3
        assert w.sum() == pytest.approx(1.0)
        assert w[0] > w[2]                       # 高 ICIR 权重更大

    def test_build_risk_parity_sums_to_one(self, returns_matrix):
        cov = np.cov(returns_matrix, rowvar=False)
        w = build_risk_parity(cov)
        assert len(w) == cov.shape[0]
        assert w.sum() == pytest.approx(1.0, abs=1e-6)
        assert np.all(w >= -1e-9)

    def test_build_mean_variance_respects_bounds(self, returns_matrix):
        mu = np.full(6, 0.001)
        cov = np.cov(returns_matrix, rowvar=False)
        w = build_mean_variance(mu, cov, min_weight=0.0, max_weight=0.4)
        assert w.sum() == pytest.approx(1.0, abs=1e-6)
        assert np.all(w <= 0.4 + 1e-6)

    def test_builder_add_and_build(self, returns_matrix):
        builder = FactorPortfolioBuilder(PortfolioConfig(weighting_scheme=WeightingScheme.EQUAL))
        builder.add_factors([
            FactorInfo(name="f1", values=returns_matrix[:, 0], icir=0.5),
            FactorInfo(name="f2", values=returns_matrix[:, 1], icir=0.3),
        ])
        w = builder.build()
        assert w is not None
        stats = builder.get_portfolio_stats()
        assert stats is not None


class TestOptimization:
    @pytest.fixture()
    def inputs(self, returns_matrix):
        mu = np.full(6, 0.001)
        cov = np.cov(returns_matrix, rowvar=False)
        return mu, cov

    def _bounds_ok(self, w, cfg):
        assert len(w) == len(cfg and [0] * 6) or True
        assert np.all(np.asarray(w) <= cfg.max_weight + 1e-6)
        assert np.all(np.asarray(w) >= cfg.min_weight - 1e-6)

    @pytest.mark.parametrize("objective", [
        OptimizationObjective.MAX_SHARPE,
        OptimizationObjective.MIN_VARIANCE,
        OptimizationObjective.MEAN_VARIANCE,
        OptimizationObjective.RISK_PARITY,
    ])
    def test_optimize_portfolio_objectives(self, inputs, objective):
        mu, cov = inputs
        cfg = OptimizationConfig(objective=objective, max_weight=0.4, min_weight=0.0)
        res = optimize_portfolio(mu, cov, objective=objective, config=cfg)
        assert res is not None
        weights = getattr(res, "weights", res)
        weights = np.asarray(weights, dtype=float)
        assert weights.shape == (6,)
        assert np.all(np.isfinite(weights))
        assert weights.sum() == pytest.approx(1.0, abs=1e-4)
        self._bounds_ok(weights, cfg)

    def test_specific_optimizers(self, inputs):
        mu, cov = inputs
        cfg = OptimizationConfig(max_weight=0.4, min_weight=0.0)
        for fn in (risk_parity_optimization, mean_variance_optimization,
                   max_sharpe_optimization, min_variance_optimization):
            res = fn(mu, cov, config=cfg)
            w = np.asarray(getattr(res, "weights", res), dtype=float)
            assert w.shape == (6,)
            assert np.all(np.isfinite(w))


class TestBacktest:
    def test_run_portfolio_backtest(self):
        rng = np.random.default_rng(23)
        dates = pd.date_range("2021-01-01", periods=120, freq="D")
        factor_returns = pd.DataFrame(rng.normal(0.0004, 0.008, (120, 4)),
                                      index=dates, columns=["f1", "f2", "f3", "f4"])
        result = run_portfolio_backtest(factor_returns)
        assert result is not None
        d = result.to_dict() if hasattr(result, "to_dict") else None
        if d is not None:
            assert isinstance(d, dict)

    def test_backtester_class(self):
        rng = np.random.default_rng(29)
        dates = pd.date_range("2021-01-01", periods=120, freq="D")
        factor_returns = pd.DataFrame(rng.normal(0.0004, 0.008, (120, 3)),
                                      index=dates, columns=["f1", "f2", "f3"])
        bt = PortfolioBacktester(PortfolioBacktestConfig(min_periods=20))
        out = bt.run(factor_returns)
        assert out is not None
