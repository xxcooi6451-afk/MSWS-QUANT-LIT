"""GP v2.0 搜索策略基类"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..initialization.heuristic_seeding import ExpressionTree
from ..objectives import FitnessObjective


@dataclass
class SearchConfig:
    population_size: int = 200
    max_generations: int = 100
    max_depth: int = 6
    min_depth: int = 2
    tournament_size: int = 2
    crossover_prob: float = 0.7
    mutation_prob: float = 0.3
    elite_ratio: float = 0.1
    stagnation_generations: int = 20
    target_fitness: float | None = None
    n_jobs: int = -1
    random_state: int | None = None
    algorithm_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchState:
    generation: int = 0
    population: list[ExpressionTree] = field(default_factory=list)
    fitness_values: list[np.ndarray] = field(default_factory=list)
    best_individual: ExpressionTree | None = None
    best_fitness: np.ndarray | None = None
    history: list[dict] = field(default_factory=list)
    start_time: float = 0.0
    elapsed_time: float = 0.0

    def get_stats(self) -> dict:
        return {
            'generation': self.generation,
            'pop_size': len(self.population),
            'best_fitness': self.best_fitness.tolist() if self.best_fitness is not None else None,
            'elapsed_time': self.elapsed_time,
            'history_len': len(self.history)
        }


class SearchCallback(ABC):
    @abstractmethod
    def on_generation_start(self, state: SearchState) -> None:
        pass
    @abstractmethod
    def on_generation_end(self, state: SearchState) -> None:
        pass
    @abstractmethod
    def on_improvement(self, state: SearchState, improvement: float) -> None:
        pass
    @abstractmethod
    def on_stagnation(self, state: SearchState, stagnation_count: int) -> None:
        pass
    @abstractmethod
    def on_convergence(self, state: SearchState, converged: bool, reason: str) -> None:
        pass


class LoggingCallback(SearchCallback):
    def __init__(self, logger: logging.Logger = None, log_interval: int = 1):
        self.logger = logger or logging.getLogger(__name__)
        self.log_interval = log_interval
    def on_generation_start(self, state: SearchState) -> None:
        if state.generation % self.log_interval == 0:
            self.logger.info("Generation " + str(state.generation) + " started")
    def on_generation_end(self, state: SearchState) -> None:
        if state.generation % self.log_interval == 0:
            best = state.best_fitness[0] if state.best_fitness is not None else 0
            self.logger.info("Generation " + str(state.generation) + " ended, best: " + str(best))
    def on_improvement(self, state: SearchState, improvement: float) -> None:
        del state
        self.logger.info("Improvement: " + str(improvement))
    def on_stagnation(self, state: SearchState, stagnation_count: int) -> None:
        del state
        self.logger.warning("Stagnation detected: " + str(stagnation_count) + " generations")
    def on_convergence(self, state: SearchState, converged: bool, reason: str) -> None:
        del state
        if converged:
            self.logger.info("Converged: " + reason)


class CheckpointCallback(SearchCallback):
    def __init__(self, checkpoint_dir: str, interval: int = 10):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.interval = interval
    def on_generation_end(self, state: SearchState) -> None:
        if state.generation % self.interval == 0:
            self._save_checkpoint(state)
    def _save_checkpoint(self, state: SearchState):
        import pickle
        path = self.checkpoint_dir / ("checkpoint_gen_" + str(state.generation) + ".pkl")
        with path.open('wb') as f:
            pickle.dump({
                'generation': state.generation,
                'population': state.population,
                'fitness_values': state.fitness_values,
                'best_individual': state.best_individual,
                'best_fitness': state.best_fitness,
                'history': state.history
            }, f)


class EarlyStoppingCallback(SearchCallback):
    def __init__(self, patience: int = 20, min_improvement: float = 1e-6):
        self.patience = patience
        self.min_improvement = min_improvement
        self.best_fitness = -np.inf
        self.counter = 0
        self.should_stop = False
    def on_generation_end(self, state: SearchState) -> None:
        if state.best_fitness is not None:
            current = state.best_fitness[0]
            if current > self.best_fitness + self.min_improvement:
                self.best_fitness = current
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.should_stop = True
    def on_convergence(self, state: SearchState, converged: bool, reason: str) -> None:
        del state, converged, reason
        if self.should_stop:
            "Early stopping: no improvement for " + str(self.patience) + " generations"


    def on_generation_start(self, state: SearchState) -> None:
        pass
    def on_improvement(self, state: SearchState, improvement: float) -> None:
        pass
    def on_stagnation(self, state: SearchState, stagnation_count: int) -> None:
        pass

class BaseSearchStrategy(ABC):
    def __init__(self, config: SearchConfig):
        self.config = config
        self.state = SearchState()
        self.callbacks: list[SearchCallback] = []
        self.objectives: list[FitnessObjective] = []
        self.operators = None
        self.evaluator = None
        if config.random_state is not None:
            np.random.seed(config.random_state)
            import random
            random.seed(config.random_state)

    def add_callback(self, callback: SearchCallback):
        self.callbacks.append(callback)

    def set_objectives(self, objectives: list[FitnessObjective]):
        self.objectives = objectives

    def set_evaluator(self, evaluator):
        self.evaluator = evaluator

    def set_operators(self, operators):
        self.operators = operators

    def set_data(self, factor_panel, returns_panel):
        """注入行情面板。

        GPv2 的评估链路需要 factor/returns 面板，而策略对象本身不该持有
        数据副本；默认实现仅做记录，子类可按需转交给内部评估器。
        """
        self.factor_panel = factor_panel
        self.returns_panel = returns_panel

    @abstractmethod
    def initialize_population(self) -> list[ExpressionTree]:
        pass

    @abstractmethod
    def evaluate_population(self, population: list[ExpressionTree]) -> list[np.ndarray]:
        pass

    @abstractmethod
    def select_parents(self, population: list[ExpressionTree],
                       fitness_values: list[np.ndarray]) -> list[ExpressionTree]:
        pass

    @abstractmethod
    def generate_offspring(self, parents: list[ExpressionTree]) -> list[ExpressionTree]:
        pass

    @abstractmethod
    def environmental_selection(self, combined_pop: list[ExpressionTree],
                                 combined_fitness: list[np.ndarray]) -> list[ExpressionTree]:
        pass

    def _notify_generation_start(self):
        for cb in self.callbacks:
            cb.on_generation_start(self.state)

    def _notify_generation_end(self):
        for cb in self.callbacks:
            cb.on_generation_end(self.state)

    def _notify_improvement(self, improvement: float):
        for cb in self.callbacks:
            cb.on_improvement(self.state, improvement)

    def _notify_stagnation(self, stagnation_count: int):
        for cb in self.callbacks:
            cb.on_stagnation(self.state, stagnation_count)

    def _notify_convergence(self, converged: bool, reason: str):
        for cb in self.callbacks:
            cb.on_convergence(self.state, converged, reason)

    def _check_convergence(self) -> tuple[bool, str]:
        if (
            self.config.target_fitness is not None
            and self.state.best_fitness is not None
            and self.state.best_fitness[0] >= self.config.target_fitness
        ):
            return True, "Target fitness " + str(self.config.target_fitness) + " reached"
        for cb in self.callbacks:
            if isinstance(cb, EarlyStoppingCallback) and cb.should_stop:
                return True, "Early stopping triggered"
        return False, "Not converged"

    def run(self, population: list[ExpressionTree] = None) -> SearchState:
        self.state.start_time = time.time()
        if population is None:
            population = self.initialize_population()
        self.state.population = population
        self.state.fitness_values = self.evaluate_population(population)
        self._update_best()
        for cb in self.callbacks:
            cb.on_generation_start(self.state)
        stagnation_count = 0
        for gen in range(self.config.max_generations):
            self.state.generation = gen
            self.state.elapsed_time = time.time() - self.state.start_time
            self._notify_generation_start()
            parents = self.select_parents(self.state.population, self.state.fitness_values)
            offspring = self.generate_offspring(parents)
            offspring_fitness = self.evaluate_population(offspring)
            combined_pop = self.state.population + offspring
            combined_fitness = self.state.fitness_values + offspring_fitness
            new_population = self.environmental_selection(combined_pop, combined_fitness)
            self.state.population = new_population
            self.state.fitness_values = [f for i, f in enumerate(combined_fitness) if combined_pop[i] in new_population]
            improvement = self._update_best()
            if improvement > 1e-10:
                self._notify_improvement(improvement)
                stagnation_count = 0
            else:
                stagnation_count += 1
                if stagnation_count >= self.config.stagnation_generations:
                    self._notify_stagnation(stagnation_count)
            self.state.history.append({
                'generation': gen,
                'best_fitness': self.state.best_fitness.tolist() if self.state.best_fitness is not None else None,
                'pop_size': len(self.state.population),
                'stagnation': stagnation_count
            })
            self._notify_generation_end()
            converged, reason = self._check_convergence()
            if converged:
                self._notify_convergence(True, reason)
                break
        self.state.elapsed_time = time.time() - self.state.start_time
        self._notify_convergence(False, "Max generations reached")
        return self.state

    def _update_best(self) -> float:
        if not self.state.fitness_values:
            return 0.0
        best_idx = np.argmax([f[0] for f in self.state.fitness_values])
        best_fitness = self.state.fitness_values[best_idx]
        best_individual = self.state.population[best_idx]
        improvement = 0.0
        if self.state.best_fitness is not None:
            improvement = best_fitness[0] - self.state.best_fitness[0]
        self.state.best_fitness = best_fitness
        self.state.best_individual = best_individual
        return improvement

    def get_best_individuals(self, top_k: int = 10) -> list[tuple[ExpressionTree, np.ndarray]]:
        if not self.state.fitness_values:
            return []
        sorted_idx = np.argsort([f[0] for f in self.state.fitness_values])[::-1]
        return [
            (self.state.population[idx], self.state.fitness_values[idx])
            for idx in sorted_idx[:top_k]
            if idx < len(self.state.population)
        ]


# 尚未接线的算法名 -> 原因。目前三种算法都已接线，保留该表作为扩展点：
# 未来新增算法时可先登记缺口，让调用方拿到明确的 NotImplementedError 而不是
# 令人困惑的 ModuleNotFoundError。
_STRATEGY_GAPS: dict[str, str] = {}


def create_search_strategy(algorithm: str, config: SearchConfig) -> BaseSearchStrategy:
    """按名字构造搜索策略。

    已接线：``nsga2`` / ``nsga3`` / ``moead``。未登记在 ``_STRATEGY_GAPS``
    的未知名字抛 ``ValueError``。
    """
    algorithm = algorithm.lower()
    gap = _STRATEGY_GAPS.get(algorithm)
    if gap is not None:
        raise NotImplementedError(
            f"search strategy {algorithm!r} 尚未接线：{gap}。"
        )
    if algorithm == 'nsga2':
        from .nsga2 import NSGA2Search
        return NSGA2Search(config)
    if algorithm == 'nsga3':
        from .nsga3 import NSGA3Search
        return NSGA3Search(config)
    if algorithm == 'moead':
        from .moead import MOEADSearch
        return MOEADSearch(config)
    raise ValueError("Unknown algorithm: " + algorithm)


__all__ = [
    'SearchConfig',
    'SearchState',
    'SearchCallback',
    'LoggingCallback',
    'CheckpointCallback',
    'EarlyStoppingCallback',
    'BaseSearchStrategy',
    'create_search_strategy',
]
