""""GP v2.0 NSGA-III Multi-Objective Optimization

For 3+ objectives, reference-point based non-dominated sorting
Reference: Deb & Jain (2014)
"""

from dataclasses import dataclass

import numpy as np

from ..objectives import ObjectiveFactory
from .base import SearchConfig
from .nsga2 import GPv2BackedStrategy


@dataclass
class NSGA3Config:
    """NSGA-III 配置（必须先于 NSGA3 定义，注解在定义期求值）。"""

    n_objectives: int = 4
    n_divisions: int = 12
    population_size: int = 200
    crossover_prob: float = 0.7
    mutation_prob: float = 0.3
    tournament_size: int = 2
    elite_ratio: float = 0.1


class ReferencePointGenerator:
    @staticmethod
    def generate(n_objectives: int, n_divisions: int) -> np.ndarray:
        points = []
        def gen_rec(rem: int, cur: list[float], depth: int):
            if depth == n_objectives - 1:
                cur.append(rem / n_divisions)
                points.append(cur.copy())
                cur.pop()
                return
            for i in range(rem + 1):
                cur.append(i / n_divisions)
                gen_rec(rem - i, cur, depth + 1)
                cur.pop()
        gen_rec(n_divisions, [], 0)
        if not points:
            points = [np.ones(n_objectives) / n_objectives]
        return np.array(points)

    @staticmethod
    def normalize_objectives(objectives: np.ndarray, ideal: np.ndarray, nadir: np.ndarray) -> np.ndarray:
        denom = nadir - ideal
        denom[denom == 0] = 1.0
        return (objectives - ideal) / denom

class NSGA3:
    def __init__(self, config: NSGA3Config):
        self.config = config
        from ..objectives import DEFAULT_MULTI_OBJECTIVE_CONFIGS
        # 直接复用默认配置，不要就地重建：ObjectiveConfig 没有 direction
        # 字段（原实现一构造就 TypeError），而目标方向由目标类自身决定，
        # 复用后 Turnover 的 minimize 语义也能一并保住。
        self.objectives = ObjectiveFactory.create_multi_objective(
            list(DEFAULT_MULTI_OBJECTIVE_CONFIGS)[:config.n_objectives]
        )
        self.ref_points = ReferencePointGenerator.generate(config.n_objectives, config.n_divisions)
        self.n_ref_points = len(self.ref_points)
        print(f"NSGA-III init: {config.n_objectives} objectives, {self.n_ref_points} ref points")

    def fast_non_dominated_sort(self, population, fitness_values):
        n = len(population)
        if n == 0:
            return []
        S = [[] for _ in range(n)]
        n_dom = [0] * n
        fronts = [[]]
        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                if self._dominates(fitness_values[p], fitness_values[q]):
                    S[p].append(q)
                elif self._dominates(fitness_values[q], fitness_values[p]):
                    n_dom[p] += 1
            if n_dom[p] == 0:
                fronts[0].append(p)
        i = 0
        while i < len(fronts) and fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in S[p]:
                    n_dom[q] -= 1
                    if n_dom[q] == 0:
                        next_front.append(q)
            i += 1
            if next_front:
                fronts.append(next_front)
        # 原实现 `while fronts[i]` 在最后一个前沿之后会越界，且
        # `return fronts[:-1]` 会在只有单个前沿时把结果整个丢掉。
        return [front for front in fronts if front]

    def _dominates(self, f1, f2):
        # 按每个目标自己的方向判定：默认配置里 Turnover 是 minimize，
        # 统一按「越大越好」比较会把该维度判反。
        better = False
        for i, (v1, v2) in enumerate(zip(f1, f2, strict=False)):
            direction = "maximize"
            if i < len(self.objectives):
                direction = getattr(self.objectives[i], "direction", "maximize")
            if direction == "minimize":
                if v1 > v2:
                    return False
                if v1 < v2:
                    better = True
            else:
                if v1 < v2:
                    return False
                if v1 > v2:
                    better = True
        return better

    def normalized_front(self, fitness_values, fronts) -> np.ndarray:
        """把前沿归一化到「0 = 最优、1 = 最差」的坐标。

        NSGA-III 的参考点落在「和为 1」的单纯形上，整套归一化体系按最小化
        语义设计。GPv2 的 fitness 方向是混合的（默认 4 目标里 Turnover 是
        minimize），所以先按各自方向取负统一成最小化，再求 ideal / nadir。

        原实现直接用 ``np.min`` 当 ideal：对最大化目标那是最差值，会把最好的
        点映射到 1，整条前沿落到参考点体系的远端。
        """
        all_f = np.asarray([fitness_values[i] for f in fronts for i in f],
                           dtype=float)
        if all_f.size == 0:
            return all_f
        n_obj = all_f.shape[1]
        signs = np.ones(n_obj, dtype=float)
        for i in range(min(n_obj, len(self.objectives))):
            if getattr(self.objectives[i], "direction", "maximize") == "maximize":
                signs[i] = -1.0
        oriented = all_f * signs
        ideal = oriented.min(axis=0)
        nadir = oriented.max(axis=0)
        return ReferencePointGenerator.normalize_objectives(oriented, ideal, nadir)

    def associate_to_reference_points(self, fitness_values, fronts):
        norm = self.normalized_front(fitness_values, fronts)

        assoc = {}
        idx = 0
        for front in fronts:
            for ind_idx in front:
                obj_vec = norm[idx]
                dists = []
                for ref in self.ref_points:
                    proj = np.dot(obj_vec, ref) / (np.dot(ref, ref) + 1e-10) * ref
                    perp = np.linalg.norm(obj_vec - proj)
                    dists.append(perp)
                assoc[ind_idx] = np.argmin(dists)
                idx += 1
        return assoc

    def niche_selection(self, front, fitness_values, assoc, ref_counts, n_select):
        selected = []
        remaining = front.copy()
        while len(selected) < n_select and remaining:
            ref_c = {ref: ref_counts.get(ref, 0) for ref in {assoc[i] for i in remaining}}
            if not ref_c:
                break
            min_c = min(ref_c.values())
            cand_refs = [r for r, c in ref_c.items() if c == min_c]
            candidates = [i for i in remaining if assoc[i] in cand_refs]
            if not candidates:
                break
            if min_c == 0:
                chosen = np.random.choice(candidates)
            else:
                chosen = min(candidates, key=lambda i: self._perp_dist(fitness_values[i], assoc[i]))
            selected.append(chosen)
            remaining.remove(chosen)
            ref_counts[assoc[chosen]] = ref_counts.get(assoc[chosen], 0) + 1
        return selected

    def _perp_dist(self, fitness, ref_idx):
        ref = self.ref_points[ref_idx]
        obj = np.array(fitness)
        proj = np.dot(obj, ref) / (np.dot(ref, ref) + 1e-10) * ref
        return np.linalg.norm(obj - proj)

    def environmental_selection(self, population, fitness_values):
        fronts = self.fast_non_dominated_sort(population, fitness_values)
        assoc = self.associate_to_reference_points(fitness_values, fronts)
        new_pop, new_fit = [], []
        ref_counts = {}
        for front in fronts:
            if len(new_pop) + len(front) <= self.config.population_size:
                for i in front:
                    new_pop.append(population[i])
                    new_fit.append(fitness_values[i])
                    ref_counts[assoc[i]] = ref_counts.get(assoc[i], 0) + 1
            else:
                n_need = self.config.population_size - len(new_pop)
                sel = self.niche_selection(front, fitness_values, assoc, ref_counts, n_need)
                for i in sel:
                    new_pop.append(population[i])
                    new_fit.append(fitness_values[i])
                    ref_counts[assoc[i]] = ref_counts.get(assoc[i], 0) + 1
                break
        return new_pop, new_fit

def create_nsga3(config=None):
    from .nsga3 import NSGA3
    return NSGA3(config or NSGA3Config())


class NSGA3Search(GPv2BackedStrategy):
    """NSGA-III：前沿 + 参考点小生境选择。

    选父沿用锦标赛（NSGA-III 原文同样使用锦标赛），环境选择委托给 NSGA3
    的参考点关联与小生境保留，其余（种子、评估、算子）复用 GPv2 组件。
    """

    def __init__(self, config: SearchConfig):
        super().__init__(config)
        self.nsga3 = NSGA3(NSGA3Config(
            n_objectives=len(self.objectives),
            population_size=config.population_size,
            crossover_prob=config.crossover_prob,
            mutation_prob=config.mutation_prob,
            tournament_size=config.tournament_size,
            elite_ratio=config.elite_ratio,
        ))

    def select_parents(self, population, fitness_values):
        fronts, crowding = self._fronts_and_crowding(population, fitness_values)
        parents = []
        while len(parents) < len(population):
            parents.append(self.gp.nsga2.tournament_selection(
                population, fitness_values, fronts, crowding))
        return parents

    def environmental_selection(self, combined_pop, combined_fitness):
        selected, _ = self.nsga3.environmental_selection(
            combined_pop, combined_fitness)
        return selected


__all__ = [
    "NSGA3Config", "ReferencePointGenerator", "NSGA3", "create_nsga3",
    "NSGA3Search",
]
