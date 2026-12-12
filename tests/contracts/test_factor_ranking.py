"""Contracts for factor ranking and filtering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors_zoo.evaluation import FactorEvaluation
from quant.services.factor_ranking import (
    RankingCriteria,
    evaluate_factor_batch,
    rank_factors,
)


def _make_eval(name: str, ic_mean: float, ic_std: float = 0.05,
               sample: int = 100) -> FactorEvaluation:
    return FactorEvaluation(
        factor_name=name,
        ic_mean=ic_mean,
        ic_std=ic_std,
        icir=ic_mean / ic_std if ic_std > 0 else 999.0,
        ic_positive_ratio=0.8,
        t_stat=5.0,
        p_value=0.001,
        sample_count=sample,
    )


class TestRankingCriteria:
    def test_frozen(self):
        c = RankingCriteria()
        with pytest.raises(AttributeError):
            c.sort_by = "other"

    def test_defaults(self):
        c = RankingCriteria()
        assert c.sort_by == "icir"
        assert c.top_n == 20
        assert c.min_ic == 0.0
        assert c.max_turnover == 1.0
        assert c.category == "all"


class TestRankFactors:
    def test_sort_by_icir(self):
        evaluations = [
            ("factor_a", "qlib158", _make_eval("factor_a", 0.05), 0.3),
            ("factor_b", "alpha101", _make_eval("factor_b", 0.08), 0.5),
            ("factor_c", "qlib158", _make_eval("factor_c", 0.02), 0.1),
        ]
        result = rank_factors(evaluations)
        assert result[0].factor_name == "factor_b"  # Highest IC -> highest ICIR
        assert result[-1].factor_name == "factor_c"

    def test_filter_min_ic(self):
        evaluations = [
            ("good", "qlib158", _make_eval("good", 0.06), 0.3),
            ("bad", "qlib158", _make_eval("bad", 0.01), 0.3),
        ]
        criteria = RankingCriteria(min_ic=0.03)
        result = rank_factors(evaluations, criteria)
        assert len(result) == 1
        assert result[0].factor_name == "good"

    def test_filter_max_turnover(self):
        evaluations = [
            ("stable", "qlib158", _make_eval("stable", 0.05), 0.2),
            ("chaotic", "qlib158", _make_eval("chaotic", 0.05), 0.8),
        ]
        criteria = RankingCriteria(max_turnover=0.5)
        result = rank_factors(evaluations, criteria)
        assert len(result) == 1
        assert result[0].factor_name == "stable"

    def test_filter_category(self):
        evaluations = [
            ("a", "qlib158", _make_eval("a", 0.05), 0.3),
            ("b", "alpha101", _make_eval("b", 0.08), 0.3),
        ]
        criteria = RankingCriteria(category="alpha101")
        result = rank_factors(evaluations, criteria)
        assert len(result) == 1
        assert result[0].factor_name == "b"

    def test_top_n(self):
        evaluations = [
            (f"f{i}", "qlib158", _make_eval(f"f{i}", 0.01 * i), 0.3)
            for i in range(1, 10)
        ]
        criteria = RankingCriteria(top_n=3)
        result = rank_factors(evaluations, criteria)
        assert len(result) == 3

    def test_empty_input(self):
        result = rank_factors([])
        assert result == []

    def test_sort_by_turnover(self):
        evaluations = [
            ("high", "a", _make_eval("high", 0.05), 0.8),
            ("low", "a", _make_eval("low", 0.05), 0.2),
        ]
        criteria = RankingCriteria(sort_by="turnover")
        result = rank_factors(evaluations, criteria)
        assert result[0].factor_name == "low"


class TestEvaluateFactorBatch:
    def test_batch_evaluation(self):
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        symbols = [f"s{i}" for i in range(10)]
        rng = np.random.default_rng(42)

        factor1 = pd.DataFrame(
            rng.normal(0, 1, (30, 10)), index=dates, columns=symbols
        )
        factor2 = pd.DataFrame(
            rng.normal(0, 1, (30, 10)), index=dates, columns=symbols
        )
        # Create price panel where forward returns = factor1 * 0.1
        # forward_return = price_t / price_{t-1} - 1 = factor1 * 0.1
        # So price_t = price_{t-1} * (1 + factor1_{t-1} * 0.1)
        price = pd.DataFrame(100.0, index=dates, columns=symbols)
        for i in range(1, len(dates)):
            price.iloc[i] = price.iloc[i-1] * (1 + factor1.iloc[i-1] * 0.1)

        results = evaluate_factor_batch(
            {"factor1": factor1, "factor2": factor2},
            price,
            {"factor1": "test", "factor2": "test"},
        )

        assert len(results) == 2
        factor1_result = next(r for r in results if r[0] == "factor1")
        factor2_result = next(r for r in results if r[0] == "factor2")
        assert factor1_result[2].ic_mean > factor2_result[2].ic_mean
