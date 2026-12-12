"""Direct tests for the quant.selection pipeline modules.

These modules were previously only exercised indirectly through the
multi-factor backtest strategy, leaving orthogonalizer / scorer / constructor
at 28-35% coverage.
"""

import numpy as np
import pandas as pd
import pytest

from quant.selection import (
    EqualWeightScorer,
    GramSchmidtOrthogonalizer,
    ICOrthogonalizer,
    ICWeightedScorer,
    NoOrthogonalizer,
    RiskBudgetConstructor,
    RiskParityScorer,
    SectorNeutralConstructor,
    TopNConstructor,
    WeightedConstructor,
    create_constructor,
    create_orthogonalizer,
    create_pipeline,
    create_scorer,
)


@pytest.fixture()
def factors():
    rng = np.random.default_rng(7)
    symbols = ["S%02d" % i for i in range(30)]
    a = rng.normal(0, 1, len(symbols))
    b = rng.normal(0, 1, len(symbols))
    return {
        "f1": dict(zip(symbols, a, strict=False)),
        "f2": dict(zip(symbols, b, strict=False)),
        "f3": dict(zip(symbols, a * 0.9 + b * 0.1, strict=False)),
    }


class TestOrthogonalizers:
    def test_none_passthrough(self, factors):
        assert NoOrthogonalizer().transform(factors) == factors

    def test_gram_schmidt_columns_are_orthogonal(self, factors):
        out = GramSchmidtOrthogonalizer().transform(factors)
        df = pd.DataFrame(out).dropna()
        for i, c1 in enumerate(df.columns):
            for c2 in df.columns[i + 1 :]:
                dot = float(np.dot(df[c1], df[c2]))
                assert abs(dot) < 1e-8, (c1, c2, dot)

    def test_all_orthogonalizers_preserve_factor_symbol_shape(self, factors):
        """Regression: Gram-Schmidt / IC used to return {symbol: {factor}}.

        That inverted shape made the downstream scorer key on factor names and
        the constructor then "buy" factors instead of securities.
        """
        expected_factors = set(factors)
        expected_symbols = set(factors["f1"])
        for orthogonalizer in (
            NoOrthogonalizer(),
            GramSchmidtOrthogonalizer(),
            ICOrthogonalizer(ic_threshold=0.7),
        ):
            out = orthogonalizer.transform(factors)
            assert set(out) <= expected_factors, (
                type(orthogonalizer).__name__,
                sorted(out),
            )
            for name, inner in out.items():
                assert set(inner) == expected_symbols, (name, sorted(inner))

    def test_orthogonalized_output_feeds_scorer_and_constructor(self, factors):
        """End-to-end shape check across orthogonalize -> score -> construct."""
        gs = GramSchmidtOrthogonalizer().transform(factors)
        composite = EqualWeightScorer().score(gs)["composite"]
        assert set(composite) == set(factors["f1"])
        targets = TopNConstructor(top_n=3, max_weight=1.0).build(composite)
        assert set(targets) <= set(factors["f1"])

    def test_ic_orthogonalizer_drops_correlated_duplicate(self, factors):
        out = ICOrthogonalizer(ic_threshold=0.7).transform(factors)
        assert len(out) < len(factors)
        assert "f2" in out

    def test_ic_orthogonalizer_keeps_uncorrelated(self):
        # Need >2 points: with two symbols any two distinct series correlate at +/-1.
        syms = ["s%d" % i for i in range(6)]
        a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        b = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]
        f = {
            "a": dict(zip(syms, a, strict=False)),
            "b": dict(zip(syms, b, strict=False)),
        }
        out = ICOrthogonalizer(ic_threshold=0.7).transform(f)
        assert set(out) == {"a", "b"}

    def test_factory(self):
        assert isinstance(create_orthogonalizer("none"), NoOrthogonalizer)
        assert isinstance(
            create_orthogonalizer("gram_schmidt"), GramSchmidtOrthogonalizer
        )
        assert isinstance(create_orthogonalizer("ic_decorrelate"), ICOrthogonalizer)

    def test_factory_rejects_unknown(self):
        with pytest.raises(ValueError):
            create_orthogonalizer("does_not_exist")


class TestScorers:
    def test_equal_weight_averages_ranks(self, factors):
        out = EqualWeightScorer().score(factors)
        assert set(out) == {"composite"}
        vals = np.array(list(out["composite"].values()))
        assert np.all((vals > 0) & (vals <= 1))

    def test_equal_weight_empty(self):
        assert EqualWeightScorer().score({}) == {}

    def test_ic_weighted_uses_weights(self, factors):
        out = ICWeightedScorer({"f1": 1.0, "f2": 0.0, "f3": 0.0}).score(factors)
        expected = pd.Series(factors["f1"]).rank(pct=True).to_dict()
        for sym, val in out["composite"].items():
            assert abs(val - expected[sym]) < 1e-9

    def test_risk_parity_produces_composite(self, factors):
        out = RiskParityScorer().score(factors)
        assert set(out) == {"composite"}
        assert len(out["composite"]) == len(factors["f1"])

    def test_factory(self):
        # Registry names come from create_scorer's internal map.
        assert isinstance(create_scorer("equal"), EqualWeightScorer)
        assert isinstance(create_scorer("risk_parity"), RiskParityScorer)

    def test_factory_rejects_unknown(self):
        with pytest.raises(ValueError):
            create_scorer("nope")


class TestConstructors:
    @pytest.fixture()
    def scores(self):
        return {"S%02d" % i: float(30 - i) for i in range(30)}

    def test_topn_selects_n_and_normalises(self, scores):
        weights = TopNConstructor(top_n=5, max_weight=1.0).build(scores)
        assert len(weights) == 5
        assert abs(sum(weights.values()) - 1.0) < 1e-9
        assert set(weights) == {"S00", "S01", "S02", "S03", "S04"}

    def test_topn_max_weight_is_undone_by_normalisation(self, scores):
        """Known issue: build() caps then re-normalises, so the cap is lost.

        With top_n=3 and max_weight=0.3 the cap clamps each weight to 0.3, but
        the final normalisation divides by 0.9 and restores 1/3. Recorded here
        so the behaviour is explicit; enforcing a real cap needs a product
        decision (allow cash, or reject infeasible n x max_weight).
        """
        weights = TopNConstructor(top_n=3, max_weight=0.3).build(scores)
        assert len(weights) == 3
        assert abs(sum(weights.values()) - 1.0) < 1e-9
        assert all(abs(w - 1.0 / 3) < 1e-9 for w in weights.values())

    def test_long_only_drops_negatives(self):
        scores = {"a": 1.0, "b": -1.0, "c": 0.5}
        weights = TopNConstructor(top_n=3, max_weight=1.0, long_only=True).build(scores)
        assert "b" not in weights

    def test_weighted_constructor(self, scores):
        weights = WeightedConstructor(max_weight=1.0).build(scores)
        assert abs(sum(weights.values()) - 1.0) < 1e-9

    def test_risk_budget_constructor_covariance_branch(self):
        # Regression: this branch used an undefined name and raised NameError.
        cov = pd.DataFrame(
            np.diag([0.04, 0.01, 0.09, 0.16]),
            index=list("ABCD"),
            columns=list("ABCD"),
        )
        weights = RiskBudgetConstructor().build(
            {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}, cov_matrix=cov
        )
        assert set(weights) == {"C", "D"}
        assert abs(sum(weights.values()) - 1.0) < 1e-9

    def test_sector_neutral_constructor_builds(self):
        # Regression: sector grouping used an undefined name and raised NameError.
        weights = SectorNeutralConstructor(
            {"A": "tech", "B": "fin", "C": "tech"}
        ).build({"A": 1.0, "B": 2.0, "C": 3.0})
        assert weights
        assert abs(sum(weights.values()) - 1.0) < 1e-9

    def test_factory(self):
        assert isinstance(create_constructor("top_n"), TopNConstructor)
        assert isinstance(create_constructor("weighted"), WeightedConstructor)

    def test_factory_rejects_unknown(self):
        with pytest.raises(ValueError):
            create_constructor("nope")


class TestPipeline:
    def test_create_pipeline(self):
        pipe = create_pipeline()
        assert pipe is not None
        assert hasattr(pipe, "compute")

    def test_compute_ranked_returns_frames(self):
        rng = np.random.default_rng(1)
        dates = pd.date_range("2021-01-01", periods=60, freq="D")
        cols = ["S%02d" % i for i in range(10)]
        close = pd.DataFrame(
            100 + np.cumsum(rng.normal(0, 1, (60, 10)), axis=0),
            index=dates,
            columns=cols,
        )
        panel = {
            "close": close,
            "volume": pd.DataFrame(
                np.abs(rng.normal(1e6, 1e5, close.shape)), index=dates, columns=cols
            ),
        }
        out = create_pipeline().compute_ranked(panel)
        assert isinstance(out, dict)
        assert out
