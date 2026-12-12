"""BaseSearchStrategy 适配器（A4）：nsga2 / nsga3 已接线，moead 明确未接线。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.gp_v2.adapter import adapt_panel_data
from quant.factors.mining.gp_v2.search import (
    SearchConfig,
    create_search_strategy,
)


def _panel(n_dates=120, n_symbols=12, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    symbols = ["S%d" % i for i in range(n_symbols)]
    rets = rng.normal(0.0004, 0.018, (n_dates, n_symbols))
    close = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)),
                         index=dates, columns=symbols)
    volume = pd.DataFrame(rng.lognormal(15, 0.4, (n_dates, n_symbols)),
                          index=dates, columns=symbols)
    return {"close": close, "volume": volume}


def _config(**kw):
    base = {"population_size": 6, "max_generations": 2, "max_depth": 3,
                "min_depth": 2, "n_jobs": 1, "random_state": 7}
    base.update(kw)
    return SearchConfig(**base)


@pytest.fixture()
def data():
    panel = _panel()
    returns = panel["close"].pct_change(1).shift(-1)
    return adapt_panel_data(panel, returns)


class _RecordingCallback:
    def __init__(self):
        self.events = []

    def on_generation_start(self, state):
        self.events.append("start")

    def on_generation_end(self, state):
        self.events.append("end")

    def on_improvement(self, state, improvement):
        self.events.append("improve")

    def on_stagnation(self, state, stagnation_count):
        self.events.append("stagnate")


class _StrategyCycle:
    """跑一轮完整策略周期，验证骨架真的可用。"""

    algorithm = None

    def make_strategy(self):
        return create_search_strategy(self.algorithm, _config())

    def test_full_cycle(self, data):
        strategy = self.make_strategy()
        strategy.set_data(data.factor_panel, data.returns_panel)

        population = strategy.initialize_population()
        assert population

        fitness = strategy.evaluate_population(population)
        assert len(fitness) == len(population)

        parents = strategy.select_parents(population, fitness)
        assert len(parents) == len(population)

        offspring = strategy.generate_offspring(parents)
        assert offspring

        combined = list(population) + list(offspring)
        combined_fit = list(fitness) + list(strategy.evaluate_population(offspring))
        selected = strategy.environmental_selection(combined, combined_fit)
        assert 0 < len(selected) <= strategy.config.population_size

    def test_callbacks_are_wired(self, data):
        strategy = self.make_strategy()
        callback = _RecordingCallback()
        strategy.add_callback(callback)
        strategy._notify_generation_start()
        strategy._notify_generation_end()
        assert callback.events == ["start", "end"]

    def test_data_is_forwarded_to_evaluator(self, data):
        strategy = self.make_strategy()
        strategy.set_data(data.factor_panel, data.returns_panel)
        assert strategy.gp.evaluator._factor_panel is not None

    def test_offspring_are_not_all_clones(self, data):
        # 回归：一度只用 GeneticOperators.reproduce（仅复制树），子代与父代
        # 完全同构，种群随即塌缩。
        strategy = self.make_strategy()
        strategy.set_data(data.factor_panel, data.returns_panel)
        population = strategy.initialize_population()
        fitness = strategy.evaluate_population(population)
        parents = strategy.select_parents(population, fitness)
        offspring = strategy.generate_offspring(parents)
        assert len({str(ind) for ind in offspring}) > 1

    def test_diversity_survives_three_generations(self, data):
        strategy = self.make_strategy()
        strategy.set_data(data.factor_panel, data.returns_panel)
        population = strategy.initialize_population()
        fitness = strategy.evaluate_population(population)
        for _ in range(3):
            parents = strategy.select_parents(population, fitness)
            offspring = strategy.generate_offspring(parents)
            combined = list(population) + list(offspring)
            combined_fitness = list(fitness) + list(
                strategy.evaluate_population(offspring))
            population = strategy.environmental_selection(
                combined, combined_fitness)
            fitness = strategy.evaluate_population(population)
        # 修复前这里会塌缩到 1（种群被单一表达式占满）
        assert len({str(ind) for ind in population}) > 1


class TestNSGA2Search(_StrategyCycle):
    algorithm = "nsga2"

    def test_environmental_selection_skips_duplicate_expressions(self, data):
        """名额内不得用同一表达式的副本填坑。

        回归：常量叶子修好后单个体取得决定性优势，同一表达式的 6 个副本
        一起进入 front 0 并占满全部名额，种群 3 代内塌缩成 1 棵（实测）。
        合并池里明明还有其它不同表达式，选择就不该被副本挤占。
        """
        strategy = self.make_strategy()
        strategy.set_data(data.factor_panel, data.returns_panel)
        population = strategy.initialize_population()
        fitness = strategy.evaluate_population(population)
        best = max(range(len(population)), key=lambda i: fitness[i][0])
        combined = list(population) + [population[best]] * len(population)
        combined_fitness = list(fitness) + [fitness[best]] * len(population)
        selected = strategy.environmental_selection(combined, combined_fitness)
        assert len(selected) == strategy.config.population_size
        assert len({str(ind) for ind in selected}) > 1
        assert len({str(ind) for ind in selected}) == len(population)


class TestNSGA3Search(_StrategyCycle):
    algorithm = "nsga3"

    def test_uses_reference_point_selection(self, data):
        strategy = self.make_strategy()
        assert strategy.nsga3.n_ref_points > 0


class TestMOEADSearch(_StrategyCycle):
    algorithm = "moead"

    def make_strategy(self):
        # 2 划分 -> 10 个权重向量，测试规模可控
        return create_search_strategy(
            self.algorithm, _config(algorithm_params={"n_divisions": 2}))

    def test_population_size_follows_weight_count(self, data):
        strategy = self.make_strategy()
        assert strategy.moead.n_weights == 10
        assert strategy.config.population_size == strategy.moead.n_weights
