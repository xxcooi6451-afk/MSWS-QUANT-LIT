"""The GP search must not evaluate the same population twice per generation.

``fit`` needs the factor values for the objectives *and* for the diversity
update.  It used to build them twice (two full population evaluations plus two
``_get_factor_data`` rebuilds per generation), which doubled the cost of the
hottest part of the search.  These tests pin the single-evaluation invariant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.factors.mining.gp_v2.adapter import adapt_panel_data
from quant.factors.mining.gp_v2.initialization.heuristic_seeding import (
    ExpressionTree,
)
from quant.factors.mining.gp_v2.operators.adaptive_controller import (
    AdaptiveController,
)
from quant.factors.mining.gp_v2.search.gp_v2_search import (
    GPv2Config,
    GPv2Search,
)

POPULATION = 24
GENERATIONS = 3


class _StubIndividual:
    def __init__(self, expression, value, calls, *, fail=False):
        self.expression = expression
        self.value = value
        self.calls = calls
        self.fail = fail

    def __str__(self):
        return self.expression

    def evaluate(self, data):
        self.calls.append(self.expression)
        if self.fail:
            raise ValueError("broken expression")
        if isinstance(data, dict) and "shape" in data:
            return np.full(data["shape"], self.value, dtype=float)
        return np.asarray([self.value], dtype=float)


class _MeanObjective:
    def compute(self, factor_values, returns_mean):
        del returns_mean
        return float(np.mean(factor_values))


def _memo_search():
    search = _search()
    search.nsga2.objectives = [_MeanObjective()]
    return search


def _fixture_data(n_days=200, n_assets=20, seed=13):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B")
    assets = [f"A{i:03d}" for i in range(n_assets)]
    close = pd.DataFrame(
        100.0 * np.cumprod(1 + rng.standard_normal((n_days, n_assets)) * 0.01, axis=0),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.integers(100_000, 900_000, (n_days, n_assets)), index=dates, columns=assets
    )
    panel = {"close": close, "volume": volume}
    return adapt_panel_data(panel, close.pct_change(5).shift(-5))


def _search():
    config = GPv2Config(
        population_size=POPULATION,
        max_generations=GENERATIONS,
        max_depth=3,
        n_jobs=1,
        checkpoint_path=None,
        resume_from_checkpoint=False,
    )
    return GPv2Search(config)


def test_factor_data_is_built_once_per_generation(monkeypatch):
    calls = {"count": 0}
    original = GPv2Search._get_factor_data

    def counting(self):
        calls["count"] += 1
        return original(self)

    monkeypatch.setattr(GPv2Search, "_get_factor_data", counting)

    data = _fixture_data()
    search = _search()
    search.fit(data.factor_panel, data.returns_panel)

    assert calls["count"] == GENERATIONS


def test_diversity_update_reuses_the_evaluated_values(monkeypatch):
    batches = []
    original_eval = GPv2Search._evaluate_population

    def spy_eval(self, factor_data=None):
        result = original_eval(self, factor_data)
        batches.append(list(self._evaluated_factor_values))
        return result

    monkeypatch.setattr(GPv2Search, "_evaluate_population", spy_eval)

    captured = {}
    original_update = AdaptiveController.update

    def spy(self, population, fitness_values, factor_values=None):
        captured["values"] = factor_values
        return original_update(self, population, fitness_values, factor_values)

    monkeypatch.setattr(AdaptiveController, "update", spy)

    data = _fixture_data()
    search = _search()
    search.fit(data.factor_panel, data.returns_panel)

    handed_over = captured.get("values")
    cached = search._evaluated_factor_values
    assert handed_over is not None and cached is not None
    assert len(handed_over) == len(cached) == POPULATION
    # 存活者可能同时来自父代和子代，因此不要求它们来自同一个批次；
    # 但每个数组对象都必须来自此前的评估缓存，不能为多样性更新重新计算。
    evaluated_ids = {id(value) for batch in batches for value in batch}
    assert all(id(value) in evaluated_ids for value in handed_over)


def test_each_generation_evaluates_exactly_the_expected_batches(monkeypatch):
    """首批评估一次，此后每代只评估子代，存活者不在下代重算。"""
    calls = {"count": 0}
    original = GPv2Search._evaluate_population

    def counting(self, factor_data=None):
        calls["count"] += 1
        return original(self, factor_data)

    monkeypatch.setattr(GPv2Search, "_evaluate_population", counting)

    data = _fixture_data()
    search = _search()
    assert search.config.use_environmental_selection is True
    search.fit(data.factor_panel, data.returns_panel)
    assert calls["count"] == GENERATIONS + 1


def test_cache_is_not_reused_across_different_population_sizes():
    """A stale cache must never be zipped against a different population."""
    data = _fixture_data()
    search = _search()
    search.fit(data.factor_panel, data.returns_panel)

    original_len = len(search.population)
    search.population = search.population[:-1]  # shrink behind the cache
    values = search._population_factor_values()
    assert len(values) == original_len - 1


def test_duplicate_expressions_are_evaluated_once_per_batch():
    calls = []
    search = _memo_search()
    search.population = [
        _StubIndividual("close", 1.0, calls),
        _StubIndividual("open", 2.0, calls),
        _StubIndividual("close", 1.0, calls),
    ]

    fitness = search._evaluate_population(factor_data={})

    assert calls == ["close", "open"]
    assert fitness == [[1.0], [2.0], [1.0]]
    cached = search._evaluated_factor_values
    assert cached[0] is cached[2]


def test_commutative_gp_v2_trees_are_evaluated_once_per_batch(monkeypatch):
    calls = []
    search = _memo_search()
    trees = [
        ExpressionTree.from_lisp("(add close volume)"),
        ExpressionTree.from_lisp("(add volume close)"),
    ]
    original = ExpressionTree.evaluate

    def counting(self, data):
        if self.value is None:
            calls.append(str(self))
        return original(self, data)

    monkeypatch.setattr(ExpressionTree, "evaluate", counting)
    search.population = trees
    data = {
        "close": np.asarray([1.0, 2.0]),
        "volume": np.asarray([3.0, 4.0]),
    }

    fitness = search._evaluate_population(factor_data=data)

    assert len(calls) == 1
    assert fitness[0] == fitness[1]
    assert search._evaluated_factor_values[0] is search._evaluated_factor_values[1]


def test_legacy_default_window_tree_uses_window_ten():
    search = _memo_search()
    tree = ExpressionTree.from_lisp("(ts_rank (ts_mean_10 close))")
    search.population = [tree]
    data = {"close": np.arange(1.0, 31.0)}

    search._evaluate_population(factor_data=data)

    actual = search._evaluated_factor_values[0]
    expected = ExpressionTree.from_lisp("(ts_rank_10 (ts_mean_10 close))").evaluate(
        data
    )
    assert actual is not None
    np.testing.assert_allclose(actual, expected)


def test_panel_commutative_gp_v2_trees_are_evaluated_once(monkeypatch):
    calls = []
    data = _fixture_data(n_days=20, n_assets=12)
    search = _memo_search()
    search.config.use_panel_ic = True
    search.evaluator.set_data(data.factor_panel, data.returns_panel)
    monkeypatch.setattr(
        search,
        "_get_factor_panel",
        lambda: {
            "close": data.factor_panel,
            "volume": data.factor_panel * 2,
        },
    )
    trees = [
        ExpressionTree.from_lisp("(add close volume)"),
        ExpressionTree.from_lisp("(add volume close)"),
    ]
    original = ExpressionTree.evaluate

    def counting(self, panel):
        if self.value is None:
            calls.append(str(self))
        return original(self, panel)

    monkeypatch.setattr(ExpressionTree, "evaluate", counting)
    search.population = trees

    fitness = search._evaluate_population()

    assert len(calls) == 1
    assert fitness[0] == fitness[1]
    assert search._evaluated_factor_values[0] is search._evaluated_factor_values[1]


def test_failed_expressions_are_not_memoized():
    calls = []
    search = _memo_search()
    search.population = [
        _StubIndividual("broken", 0.0, calls, fail=True),
        _StubIndividual("broken", 0.0, calls, fail=True),
    ]

    fitness = search._evaluate_population(factor_data={})

    assert calls == ["broken", "broken"]
    assert fitness == [[0.0], [0.0]]
    assert search._evaluated_factor_values == [None, None]


def test_expression_memo_does_not_cross_evaluation_batches():
    calls = []
    search = _memo_search()
    search.population = [
        _StubIndividual("close", 1.0, calls),
        _StubIndividual("close", 1.0, calls),
    ]

    search._evaluate_population(factor_data={})
    search._evaluate_population(factor_data={})

    assert calls == ["close", "close"]
    assert search.trial_ledger.n_evaluations == 2


def test_panel_evaluation_also_memoizes_duplicate_expressions(monkeypatch):
    calls = []
    data = _fixture_data(n_days=20, n_assets=12)
    search = _memo_search()
    search.config.use_panel_ic = True
    search.evaluator.set_data(data.factor_panel, data.returns_panel)
    shape = data.returns_panel.shape
    monkeypatch.setattr(search, "_get_factor_panel", lambda: {"shape": shape})
    search.population = [
        _StubIndividual("close", 1.0, calls),
        _StubIndividual("open", 2.0, calls),
        _StubIndividual("close", 1.0, calls),
    ]

    fitness = search._evaluate_population()

    assert calls == ["close", "open"]
    assert fitness[0] == fitness[2]
    cached = search._evaluated_factor_values
    assert cached[0] is cached[2]
