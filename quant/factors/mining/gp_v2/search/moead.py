"""MOEA/D"""

import random
from dataclasses import dataclass

import numpy as np

from ..objectives import ObjectiveFactory
from .base import SearchConfig
from .nsga2 import GPv2BackedStrategy


@dataclass
class MOEADConfig:
    n_objectives: int = 4
    population_size: int = 200
    n_divisions: int = 12
    neighborhood_size: int = 20
    crossover_prob: float = 0.7
    mutation_prob: float = 0.3
    max_replacements: int = 2
    delta: float = 0.9
    nr: int = 2
    decomposition: str = "tchebycheff"
    theta: float = 5.0


class WeightVectorGenerator:
    @staticmethod
    def generate(n_obj: int, n_div: int) -> np.ndarray:
        pts = []
        def rec(rem, cur, d):
            if d == n_obj - 1:
                cur.append(rem / n_div)
                pts.append(cur.copy())
                cur.pop()
                return
            for i in range(rem + 1):
                cur.append(i / n_div)
                rec(rem - i, cur, d + 1)
                cur.pop()
        rec(n_div, [], 0)
        if not pts:
            pts = [np.ones(n_obj) / n_obj]
        return np.array(pts)

    @staticmethod
    def neighbors(weights: np.ndarray, k: int) -> list[list[int]]:
        n = len(weights)
        nb = []
        for i in range(n):
            dists = np.linalg.norm(weights - weights[i], axis=1)
            nb.append(np.argsort(dists)[:k].tolist())
        return nb


class MOEAD:
    def __init__(self, config: MOEADConfig):
        self.config = config
        self.weights = WeightVectorGenerator.generate(config.n_objectives, config.n_divisions)
        self.n_weights = len(self.weights)
        self.config.population_size = self.n_weights
        self.neighbors = WeightVectorGenerator.neighbors(self.weights, config.neighborhood_size)

        from ..objectives import DEFAULT_MULTI_OBJECTIVE_CONFIGS
        # 同 NSGA3：ObjectiveConfig 没有 direction 字段，原实现一构造就
        # TypeError；复用默认配置可同时保住 Turnover 的 minimize 语义。
        self.objectives = ObjectiveFactory.create_multi_objective(
            list(DEFAULT_MULTI_OBJECTIVE_CONFIGS)[:config.n_objectives]
        )
        # 理想点按各目标方向取「最优」：maximize 维从 -inf 起步、minimize 维
        # 从 +inf 起步。统一用 -inf 会让 minimize 维（Turnover）永远推不动。
        self.ideal_point = np.array([
            -np.inf if getattr(obj, "direction", "maximize") == "maximize"
            else np.inf
            for obj in self.objectives
        ], dtype=float)
        print(f"MOEA/D: {config.n_objectives} objs, {self.n_weights} weights")

    def _tch(self, f, w, z):
        # z 是理想点，未由 upd_ideal 建立时为 -inf；此时 w * inf 在 w 为 0
        # 的分量上会得到 NaN（0 * inf），整条分解值随之污染。对非有限分量
        # 用当前点兜底，等价于该维暂时不贡献距离。
        z = np.where(np.isfinite(z), z, f)
        return np.max(w * np.abs(f - z))
    def _ws(self, f, w): return np.dot(w, f)
    def _pbi(self, f, w, z, th=5):
        z = np.where(np.isfinite(z), z, f)
        d1 = np.dot(f - z, w) / (np.linalg.norm(w) + 1e-10)
        d2 = np.linalg.norm(f - z - d1 * w)
        return d1 + th * d2

    def _dec(self, f, w):
        c = self.config.decomposition
        if c == "tchebycheff":
            return self._tch(f, w, self.ideal_point)
        if c == "weighted_sum":
            return self._ws(f, w)
        if c == "pbi":
            return self._pbi(f, w, self.ideal_point, self.config.theta)
        return self._tch(f, w, self.ideal_point)

    def upd_ideal(self, fits):
        """按目标方向维护理想点（每维取最优值）。"""
        for f in fits:
            for i, v in enumerate(f):
                if i >= len(self.objectives):
                    continue
                if getattr(self.objectives[i], "direction", "maximize") == "minimize":
                    if v < self.ideal_point[i]:
                        self.ideal_point[i] = v
                elif v > self.ideal_point[i]:
                    self.ideal_point[i] = v

    def mate_sel(self, i):
        if random.random() < self.config.delta:
            return random.sample(self.neighbors[i], 2)
        return random.sample(range(self.n_weights), 2)

    def upd_nh(self, oi, ofit, pop, fits):
        rep = 0
        w = self.weights[oi]
        ode = self._dec(np.array(ofit), w)
        order = self.neighbors[oi].copy()
        random.shuffle(order)
        for ni in order:
            if rep >= self.config.nr:
                break
            nde = self._dec(np.array(fits[ni]), w)
            if ode < nde:
                pop[ni] = pop[oi]
                fits[ni] = ofit.copy()
                rep += 1
        return rep

    def env_sel(self, pop, fits):
        self.upd_ideal(fits)
        return pop, fits


def create_moead(cfg=None):
    return MOEAD(cfg or MOEADConfig())


class MOEADSearch(GPv2BackedStrategy):
    """MOEA/D：按权重向量把多目标问题分解成一组单目标子问题。

    它的选择语义与前两个算法不同——不是「一次从合并种群选出整代」，而是
    「每个子问题保留在自身分解函数下最优的个体」。因此这里覆写选父、生成
    子代与环境选择三步，其余（种子、评估、算子）仍复用 GPv2 组件。

    种群规模由权重向量数决定，可通过 ``SearchConfig.algorithm_params`` 的
    ``n_divisions`` 调整（4 目标下 2/3/6/12 划分对应 10/20/84/455 个）。
    """

    def __init__(self, config: SearchConfig):
        super().__init__(config)
        params = dict(getattr(config, "algorithm_params", None) or {})
        self.moead = MOEAD(MOEADConfig(
            n_objectives=len(self.objectives),
            n_divisions=int(params.get("n_divisions", 3)),
            neighborhood_size=int(params.get("neighborhood_size", 6)),
            crossover_prob=config.crossover_prob,
            mutation_prob=config.mutation_prob,
            decomposition=str(params.get("decomposition", "tchebycheff")),
        ))
        # 种群的每个位置对应一个子问题（权重向量）
        self.config.population_size = self.moead.n_weights

    def select_parents(self, population, fitness_values):
        del fitness_values
        parents = []
        for i in range(len(population)):
            picks = self.moead.mate_sel(i % self.moead.n_weights)
            parents.append(population[picks[0] % len(population)])
        return parents

    def generate_offspring(self, parents):
        """每个子问题在自己的邻域内交配，再按变异概率变异。"""
        operators = self.gp.operators
        offspring = []
        for i, parent in enumerate(parents):
            picks = self.moead.mate_sel(i % self.moead.n_weights)
            other = parents[picks[1] % len(parents)]
            child, _ = operators.crossover(parent, other, self.config.crossover_prob)
            offspring.append(operators.mutate(child, self.config.mutation_prob))
        return offspring

    def environmental_selection(self, combined_pop, combined_fitness):
        """每个子问题保留在自身分解函数下得分最低（最优）的个体。"""
        fitness = [np.asarray(f, dtype=float) for f in combined_fitness]
        self.moead.upd_ideal(fitness)
        selected = []
        for weight in self.moead.weights:
            scores = [self.moead._dec(f, weight) for f in fitness]
            selected.append(combined_pop[int(np.argmin(scores))])
        return selected


__all__ = [
    "MOEADConfig", "WeightVectorGenerator", "MOEAD", "create_moead",
    "MOEADSearch",
]
