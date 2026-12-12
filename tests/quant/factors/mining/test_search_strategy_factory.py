"""gp_v2 搜索策略工厂的契约。

三种算法都已接线（NSGA-II / NSGA-III / MOEA/D），返回 BaseSearchStrategy
适配器；未知名字抛 ValueError。未接线的算法可通过 _STRATEGY_GAPS 登记，
调用方会拿到带原因的 NotImplementedError。
"""
from __future__ import annotations

import pytest

from quant.factors.mining.gp_v2.search.base import (
    BaseSearchStrategy,
    SearchConfig,
    create_search_strategy,
)


def _config(**kw):
    base = {"population_size": 4, "max_generations": 1, "max_depth": 3,
                "min_depth": 2, "n_jobs": 1}
    base.update(kw)
    return SearchConfig(**base)


class TestCreateSearchStrategy:
    @pytest.mark.parametrize("algorithm", ["nsga2", "nsga3", "moead"])
    def test_all_algorithms_are_wired(self, algorithm):
        strategy = create_search_strategy(algorithm, _config())
        assert isinstance(strategy, BaseSearchStrategy)

    def test_algorithm_name_is_case_insensitive(self):
        assert isinstance(create_search_strategy("NSGA2", _config()),
                          BaseSearchStrategy)

    def test_moead_honours_n_divisions(self):
        strategy = create_search_strategy(
            "moead", _config(algorithm_params={"n_divisions": 2}))
        assert strategy.moead.n_weights == 10
        assert strategy.config.population_size == 10

    def test_unknown_algorithm_still_raises_value_error(self):
        with pytest.raises(ValueError):
            create_search_strategy("nope", _config())
