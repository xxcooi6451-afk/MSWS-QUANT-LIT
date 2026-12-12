"""直测 quant.factors.mining.portfolio（此前 0% 覆盖）。

覆盖：FactorData / RiskModel / FactorDecomposer / RiskNeutralizer /
三个优化器 / PortfolioEvaluator / 模块级工厂函数。
"""
import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.portfolio import (
    FactorData,
    FactorDecomposer,
    ICIRWeightOptimizer,
    MeanVarianceOptimizer,
    PortfolioEvaluator,
    RiskModel,
    RiskNeutralizer,
    RiskParityOptimizer,
    create_risk_model,
    evaluate_portfolio,
    get_factor_exposure,
    run_portfolio_optimization,
)

ASSETS = ["S%02d" % i for i in range(12)]


@pytest.fixture()
def factor_matrix():
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        rng.normal(0, 1, (80, 4)),
        columns=["f1", "f2", "f3", "f4"],
        index=pd.date_range("2021-01-01", periods=80, freq="D"),
    )


@pytest.fixture()
def risk_model():
    rng = np.random.default_rng(5)
    exposure = pd.DataFrame(
        rng.normal(0, 1, (len(ASSETS), 2)),
        index=ASSETS,
        columns=["size", "value"],
    )
    factor_cov = pd.DataFrame(
        np.eye(2) * 0.04, index=["size", "value"], columns=["size", "value"]
    )
    specific = pd.Series(np.full(len(ASSETS), 0.01), index=ASSETS)
    return RiskModel(
        factor_names=["size", "value"],
        factor_cov=factor_cov,
        specific_risk=specific,
        factor_exposure=exposure,
        date=pd.Timestamp("2021-03-01"),
    )


class TestFactorData:
    def test_get_series_present_date(self):
        values = pd.DataFrame(
            {"S1": [1.0, 2.0], "S2": [np.nan, 3.0]},
            index=pd.to_datetime(["2021-01-01", "2021-01-02"]),
        )
        fd = FactorData(name="f", values=values)
        s = fd.get_series(pd.Timestamp("2021-01-01"))
        assert list(s.index) == ["S1"]          # NaN 被丢弃
        assert s.iloc[0] == 1.0

    def test_get_series_missing_date_is_empty(self):
        values = pd.DataFrame({"S1": [1.0]}, index=pd.to_datetime(["2021-01-01"]))
        fd = FactorData(name="f", values=values)
        assert fd.get_series(pd.Timestamp("2099-01-01")).empty


class TestRiskModel:
    def test_cov_matrix_shape_and_symmetry(self, risk_model):
        cov = risk_model.get_cov_matrix()
        assert cov.shape == (len(ASSETS), len(ASSETS))
        assert list(cov.index) == ASSETS
        assert np.allclose(cov.values, cov.values.T, atol=1e-12)

    def test_cov_matrix_positive_diagonal(self, risk_model):
        cov = risk_model.get_cov_matrix()
        assert np.all(np.diag(cov.values) > 0)


class TestFactorDecomposer:
    def test_transform_before_fit_raises(self, factor_matrix):
        with pytest.raises(ValueError):
            FactorDecomposer().transform(factor_matrix)

    def test_inverse_transform_before_fit_raises(self, factor_matrix):
        with pytest.raises(ValueError):
            FactorDecomposer().inverse_transform(factor_matrix)

    def test_inverse_transform_round_trip(self, factor_matrix):
        """回归：inverse_transform 曾因引用未定义的 factor_matrix 抛 NameError。"""
        dec = FactorDecomposer(random_state=0)
        dec.fit(factor_matrix)
        back = dec.inverse_transform(dec.transform(factor_matrix))
        assert list(back.columns) == list(factor_matrix.columns)
        assert np.max(np.abs(back.values - factor_matrix.values)) < 1e-8

    def test_reduced_components_still_return_full_width(self, factor_matrix):
        dec = FactorDecomposer(n_components=2, random_state=0)
        dec.fit(factor_matrix)
        back = dec.inverse_transform(dec.transform(factor_matrix))
        assert back.shape == factor_matrix.shape

    def test_loadings_and_explained_variance(self, factor_matrix):
        dec = FactorDecomposer(n_components=3, random_state=0).fit(factor_matrix)
        loadings = dec.get_factor_loadings()
        assert loadings.shape == (4, 3)
        ev = dec.get_explained_variance()
        assert len(ev) == 3
        assert np.all(ev >= 0)

    def test_orthogonal_factors(self, factor_matrix):
        dec = FactorDecomposer(n_components=3, random_state=0).fit(factor_matrix)
        orth = dec.get_orthogonal_factors(factor_matrix)
        assert orth.shape == (len(factor_matrix), 3)


class TestRiskNeutralizer:
    @pytest.fixture()
    def exposures(self):
        rng = np.random.default_rng(7)
        return pd.DataFrame(rng.normal(0, 1, (len(ASSETS), 1)), index=ASSETS, columns=["size"])

    def test_neutralize_reduces_exposure(self, exposures):
        rng = np.random.default_rng(3)
        series = pd.Series(rng.normal(0, 1, len(ASSETS)), index=ASSETS)
        series = series + 2.0 * exposures["size"]
        neu = RiskNeutralizer(risk_factors={"size": exposures})
        out = neu.neutralize(series, pd.Timestamp("2021-01-01"))
        assert len(out) == len(series)
        before = abs(np.corrcoef(series.values, exposures["size"].values)[0, 1])
        after = abs(np.corrcoef(out.values, exposures["size"].values)[0, 1])
        assert after < before
        assert after < 1e-6

    def test_neutralize_empty_returns_empty(self):
        neu = RiskNeutralizer()
        empty = pd.Series(dtype=float)
        assert neu.neutralize(empty, pd.Timestamp("2021-01-01")).empty

    def test_add_risk_factor(self, exposures):
        neu = RiskNeutralizer()
        neu.add_risk_factor("size", exposures)
        assert "size" in neu.risk_factors

    def test_neutralize_panel(self, exposures):
        rng = np.random.default_rng(4)
        panel = pd.DataFrame(
            rng.normal(0, 1, (3, len(ASSETS))),
            index=pd.date_range("2021-01-01", periods=3, freq="D"),
            columns=ASSETS,
        )
        neu = RiskNeutralizer(risk_factors={"size": exposures})
        out = neu.neutralize_panel(panel)
        assert out.shape == panel.shape


class TestOptimizers:
    @pytest.fixture()
    def expected_returns(self):
        rng = np.random.default_rng(2)
        return pd.Series(rng.normal(0.0005, 0.001, len(ASSETS)), index=ASSETS)

    @staticmethod
    def _weights_of(result):
        """optimize() returns a PortfolioResult; pull the weight series out."""
        from quant.factors.mining.portfolio import PortfolioResult

        if isinstance(result, PortfolioResult):
            return result.weights
        return result

    def _check_weights(self, result, max_abs):
        w = self._weights_of(result)
        assert isinstance(w, (pd.Series, np.ndarray))
        vals = np.asarray(w.values if isinstance(w, pd.Series) else w, dtype=float)
        assert np.all(np.isfinite(vals))
        assert len(vals) == len(ASSETS)
        assert np.max(np.abs(vals)) <= max_abs + 1e-6

    def test_mean_variance_bounds(self, expected_returns, risk_model):
        opt = MeanVarianceOptimizer(max_weight=0.2, min_weight=-0.2)
        self._check_weights(opt.optimize(expected_returns, risk_model), 0.2)

    def test_risk_parity_bounds(self, expected_returns, risk_model):
        opt = RiskParityOptimizer(max_weight=0.2, min_weight=-0.2)
        self._check_weights(opt.optimize(expected_returns, risk_model), 0.2)

    def test_icir_optimizer_bounds(self, expected_returns, risk_model):
        opt = ICIRWeightOptimizer(max_weight=0.15, min_weight=-0.15)
        self._check_weights(opt.optimize(expected_returns, risk_model), 0.15)

    def test_optimizers_accept_prev_weights(self, expected_returns, risk_model):
        prev = pd.Series(np.full(len(ASSETS), 1.0 / len(ASSETS)), index=ASSETS)
        out = MeanVarianceOptimizer(max_weight=0.2).optimize(
            expected_returns, risk_model, prev_weights=prev
        )
        assert len(self._weights_of(out)) == len(ASSETS)


class TestPortfolioEvaluator:
    def test_evaluate_returns_metrics(self):
        rng = np.random.default_rng(6)
        dates = pd.date_range("2021-01-01", periods=60, freq="D")
        returns = pd.DataFrame(rng.normal(0.0005, 0.01, (60, len(ASSETS))),
                               index=dates, columns=ASSETS)
        weights = pd.Series(np.full(len(ASSETS), 1.0 / len(ASSETS)), index=ASSETS)
        res = PortfolioEvaluator().evaluate(weights, returns)
        assert res is not None

    def test_evaluate_with_benchmark(self):
        rng = np.random.default_rng(8)
        dates = pd.date_range("2021-01-01", periods=40, freq="D")
        returns = pd.DataFrame(rng.normal(0.0005, 0.01, (40, len(ASSETS))),
                               index=dates, columns=ASSETS)
        bench = pd.Series(rng.normal(0.0004, 0.009, 40), index=dates)
        weights = pd.Series(np.full(len(ASSETS), 1.0 / len(ASSETS)), index=ASSETS)
        assert PortfolioEvaluator().evaluate(weights, returns, benchmark=bench) is not None


class TestFactories:
    def test_create_risk_model(self):
        rng = np.random.default_rng(9)
        exposures = pd.DataFrame(rng.normal(0, 1, (len(ASSETS), 2)),
                                 index=ASSETS, columns=["size", "value"])
        factor_returns = pd.DataFrame(rng.normal(0, 0.01, (60, 2)),
                                      columns=["size", "value"])
        rm = create_risk_model(exposures, factor_returns, pd.Timestamp("2021-03-01"))
        assert isinstance(rm, RiskModel)
        assert rm.get_cov_matrix().shape == (len(ASSETS), len(ASSETS))

    def test_run_portfolio_optimization_icir(self, risk_model):
        rng = np.random.default_rng(10)
        er = pd.Series(rng.normal(0.0005, 0.001, len(ASSETS)), index=ASSETS)
        out = run_portfolio_optimization(er, risk_model, optimizer_type="icir")
        assert out is not None

    def test_get_factor_exposure(self, risk_model):
        weights = pd.Series(np.full(len(ASSETS), 1.0 / len(ASSETS)), index=ASSETS)
        exp = get_factor_exposure(weights, risk_model)
        assert exp is not None

    def test_evaluate_portfolio_factory(self):
        rng = np.random.default_rng(12)
        dates = pd.date_range("2021-01-01", periods=40, freq="D")
        returns = pd.DataFrame(rng.normal(0.0005, 0.01, (40, len(ASSETS))),
                               index=dates, columns=ASSETS)
        weights = pd.Series(np.full(len(ASSETS), 1.0 / len(ASSETS)), index=ASSETS)
        assert evaluate_portfolio(weights, returns) is not None
