"""NSGA-II 搜索策略：把 GPv2 的既有组件适配到 BaseSearchStrategy 接口。

BaseSearchStrategy 只定义算法骨架（初始化 / 评估 / 选父 / 生成子代 /
环境选择），而 GPv2Search 里已经有可复用的种子器、评估逻辑与遗传算子。
这里复用它们，避免为「多算法框架」再复制一套实现（这正是 A4 长期缺口的
根因：框架当初没有和 GPv2Search 的实际数据流对齐）。
"""
from __future__ import annotations

from .base import BaseSearchStrategy, SearchConfig
from .gp_v2_search import GPv2Config, GPv2Search


class GPv2BackedStrategy(BaseSearchStrategy):
    """共享骨架：复用 GPv2 的 seed / evaluate / operator 组件。

    子类只需要实现 ``select_parents`` 与 ``environmental_selection``。
    """

    def __init__(self, config: SearchConfig):
        super().__init__(config)
        gp_config = GPv2Config(
            population_size=config.population_size,
            max_generations=config.max_generations,
            max_depth=config.max_depth,
            min_depth=config.min_depth,
            tournament_size=config.tournament_size,
            crossover_prob=config.crossover_prob,
            mutation_prob=config.mutation_prob,
            elite_ratio=config.elite_ratio,
            stagnation_generations=config.stagnation_generations,
            target_fitness=config.target_fitness,
            n_jobs=config.n_jobs,
        )
        self.gp = GPv2Search(gp_config)
        self.set_objectives(self.gp.nsga2.objectives)
        self.set_evaluator(self.gp.evaluator)
        self.set_operators(self.gp.operators)

    def set_data(self, factor_panel, returns_panel):
        """行情面板转交给底层评估器，策略本身不持有数据副本。"""
        super().set_data(factor_panel, returns_panel)
        self.gp.evaluator.set_data(factor_panel, returns_panel)

    def initialize_population(self):
        population = self.gp.seeder.generate_population(self.config.population_size)
        self.gp.population = list(population)
        return list(population)

    def evaluate_population(self, population):
        self.gp.population = list(population)
        return self.gp._evaluate_population()

    def generate_offspring(self, parents):
        """复用 GPv2Search 的「精英保留 + 变异 + 交叉」。

        注意 ``GeneticOperators.reproduce`` 只是复制树：直接用它会产生一代
        与原代完全相同的子代，实测种群会在 3 代内从 8 个唯一表达式塌缩到 1
        个。这里改走主循环同一套逻辑。
        """
        population = list(parents)
        self.gp.population = population
        self.gp.fitness_values = self.gp._evaluate_population()
        fronts, crowding = self._fronts_and_crowding(
            population, self.gp.fitness_values)
        adaptive_info = self.gp.adaptive_controller.update(
            population, [float(f[0]) for f in self.gp.fitness_values])
        return self.gp._generate_offspring(fronts, crowding, adaptive_info)

    def _fronts_and_crowding(self, population, fitness_values):
        fronts = self.gp.nsga2.fast_non_dominated_sort(population, fitness_values)
        crowding = {}
        for front in fronts:
            crowding.update(self.gp.nsga2.crowding_distance(front, fitness_values))
        return fronts, crowding


class NSGA2Search(GPv2BackedStrategy):
    """NSGA-II：锦标赛选父 + 前沿优先、拥挤度次之的环境选择。"""

    def select_parents(self, population, fitness_values):
        fronts, crowding = self._fronts_and_crowding(population, fitness_values)
        parents = []
        while len(parents) < len(population):
            parents.append(self.gp.nsga2.tournament_selection(
                population, fitness_values, fronts, crowding))
        return parents

    def environmental_selection(self, combined_pop, combined_fitness):
        """前沿优先 + 拥挤度次之，并在名额内**按表达式去重**。

        回归：常量叶子修好后，单个个体可能取得决定性优势，而同一表达式的
        多个副本会一起进入 front 0 并占满全部名额（实测 3 代内 6 个名额
        全是同一棵树，搜索随即停止探索）。现在按 (前沿, 拥挤度) 顺序取
        **不重复**的表达式，唯一表达式不足时才用副本补齐，种群规模不变。
        """
        fronts, crowding = self._fronts_and_crowding(
            combined_pop, combined_fitness)
        ranked = [sorted(front, key=lambda i: crowding.get(i, 0.0),
                         reverse=True) for front in fronts]
        selected: list[int] = []
        seen = set()
        deferred: list[int] = []
        for front in ranked:
            for idx in front:
                if len(selected) >= self.config.population_size:
                    break
                key = str(combined_pop[idx])
                if key in seen:
                    deferred.append(idx)
                    continue
                seen.add(key)
                selected.append(idx)
            if len(selected) >= self.config.population_size:
                break
        for idx in deferred:
            if len(selected) >= self.config.population_size:
                break
            selected.append(idx)
        return [combined_pop[i] for i in selected]


__all__ = ["GPv2BackedStrategy", "NSGA2Search"]
