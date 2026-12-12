'''GP v2.0 Pareto 外部归档 + Hypervolume 指标

参考文献:
Knowles and Corne (2001) Bounded Archiving Using the Hypervolume Indicator
Zitzler et al. (2003) Performance Assessment of Multiobjective Optimizers
'''

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

warnings.filterwarnings("ignore")

@dataclass
class ArchiveConfig:
    '''归档配置'''
    max_size: int = 1000
    epsilon: float = 1e-6
    hv_ref_point: list[float] | None = None
    auto_update_ref: bool = True
    deduplicate: bool = True


@dataclass(eq=False)
class ArchivedIndividual:
    # eq=False：dataclass 默认生成的 __eq__ 会逐字段比较，而 fitness 是
    # ndarray，比较结果是数组而非 bool，导致 list.index() 抛
    # "truth value of an array is ambiguous"。个体身份按对象标识区分即可，
    # 内容去重由 ParetoArchive._deduplicate 负责。
    '''归档个体'''
    expr: Any
    fitness: np.ndarray
    rank: int = 0
    crowding_distance: float = 0.0
    generation: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def dominates(self, other: 'ArchivedIndividual') -> bool:
        if self.fitness.shape != other.fitness.shape:
            return False
        better_in_any = False
        for s, o in zip(self.fitness, other.fitness, strict=False):
            if s < o - 1e-10:
                return False
            if s > o + 1e-10:
                better_in_any = True
        return better_in_any

    def is_equal(self, other: 'ArchivedIndividual', eps: float = 1e-6) -> bool:
        return np.allclose(self.fitness, other.fitness, atol=eps)


def _filter_non_dominated(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """去掉被支配的点（最小化语义）；HSO 递归依赖它快速收敛。"""
    n = len(points)
    if n <= 1:
        return points
    keep: np.ndarray = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if np.all(points[j] <= points[i]) and np.any(points[j] < points[i]):
                keep[i] = False
                break
    return points[keep]


def _hso(pts: npt.NDArray[np.float64], ref: npt.NDArray[np.float64]) -> float:
    """HSO 递归体：按最后一维切片，累加低一维的 Hypervolume。"""
    n, k = pts.shape
    if n == 0:
        return 0.0
    if n == 1:
        return float(np.prod(ref - pts[0]))
    if k == 1:
        return float(ref[0] - pts[:, 0].min())
    pts = pts[np.argsort(pts[:, -1], kind="stable")]
    volume = 0.0
    for i in range(n):
        lower = pts[i, -1]
        upper = pts[i + 1, -1] if i + 1 < n else ref[-1]
        depth = upper - lower
        if depth <= 1e-15:
            continue
        sub = _filter_non_dominated(pts[:i + 1, :-1])
        volume += depth * _hso(sub, ref[:-1])
    return volume


def _hypervolume_slicing(points: npt.NDArray[np.float64], ref_point: npt.NDArray[np.float64]) -> float:
    """HSO（Hypervolume by Slicing Objectives）精确算法，最小化语义。

    Fonseca et al. (2006)。复杂度约 O(n^(k-1))，因此只用于中低维度，
    见 ``HypervolumeCalculator.EXACT_MAX_OBJECTIVES``。
    """
    pts = _filter_non_dominated(np.asarray(points, dtype=float))
    if len(pts) == 0:
        return 0.0
    return _hso(pts, np.asarray(ref_point, dtype=float))


class HypervolumeCalculator:
    '''Hypervolume 计算器 (基于 WFG 算法简化版)

    支持 2-10 维目标，使用蒙特卡洛近似用于高维
    '''

    def __init__(self, ref_point: np.ndarray):
        self.ref_point = np.asarray(ref_point)
        self.n_obj = len(ref_point)

    # HSO 的递归成本约 O(n^(k-1))：3-5 维保持精确，更高维退化为蒙特卡洛。
    EXACT_MAX_OBJECTIVES = 5

    def compute_exact(self, points: npt.NDArray[np.float64]) -> float:
        """精确 Hypervolume；超过 ``EXACT_MAX_OBJECTIVES`` 维退化为蒙特卡洛。"""
        if len(points) == 0:
            return 0.0
        valid = points[np.all(points <= self.ref_point + 1e-10, axis=1)]
        if len(valid) == 0:
            return 0.0
        if self.n_obj == 2:
            return self._hv_2d(valid)
        if self.n_obj <= self.EXACT_MAX_OBJECTIVES:
            return _hypervolume_slicing(valid, self.ref_point)
        return self._hv_monte_carlo(valid)

    def _hv_2d(self, points: npt.NDArray[np.float64]) -> float:
        idx = np.lexsort((-points[:, 1], points[:, 0]))
        pts = points[idx]
        hv = 0.0
        prev_f2 = self.ref_point[1]
        for p in pts:
            if p[1] < prev_f2:
                hv += (self.ref_point[0] - p[0]) * (prev_f2 - p[1])
                prev_f2 = p[1]
        return hv


    def _hv_monte_carlo(self, points: npt.NDArray[np.float64], n_samples: int = 100000) -> float:
        box_volume = np.prod(self.ref_point - points.min(axis=0))
        if box_volume <= 0:
            return 0.0
        # 向量化判定，并把随机源固定下来：同一输入必得同一结果，
        # 使 HV 收敛判据可复现（原实现是逐样本 Python 循环，n=200 时
        # 单次调用就要数十秒）。
        rng = np.random.default_rng(0)
        samples = rng.uniform(low=points.min(axis=0), high=self.ref_point,
                              size=(n_samples, self.n_obj))
        dominated: npt.NDArray[np.bool_] = np.zeros(n_samples, dtype=bool)
        for p in points:
            dominated |= np.all(p <= samples + 1e-10, axis=1)
        return float(box_volume * dominated.sum() / n_samples)


class ParetoArchive:
    '''Pareto 外部归档'''

    def __init__(self, config: ArchiveConfig | None = None):
        self.config = config or ArchiveConfig()
        self.archive: list[ArchivedIndividual] = []
        self.hv_history: list[float] = []
        self.hv_calculator: HypervolumeCalculator | None = None
        self._ref_point: np.ndarray | None = None
        self._generation = 0

    def _get_fitness_array(self) -> npt.NDArray[np.float64]:
        if not self.archive:
            return np.array([]).reshape(0, 0)
        return np.array([ind.fitness for ind in self.archive])

    def _update_ref_point(self) -> None:
        if not self.archive:
            return
        # HV 计算器按最小化语义，且参考点必须比所有点更差；归档的 fitness
        # 是「越大越好」，所以先取负再找最差点。余量用加法而非乘法：
        # 乘法在 worst 为负时会把参考点推到最差点之上（体积恒为 0）。
        worst = (-self._get_fitness_array()).max(axis=0)
        candidate = worst + np.abs(worst) * 0.1 + 1e-6
        if self._ref_point is None:
            self._ref_point = candidate
        else:
            # 参考点只允许单调外扩：随前沿收缩而回退会让 HV 序列不可比，
            # check_convergence 的「连续 N 代无改进」判定随之失真。
            self._ref_point = np.maximum(self._ref_point, candidate)
        self.hv_calculator = HypervolumeCalculator(self._ref_point)

    def _is_dominated_by_archive(self, fitness: np.ndarray) -> bool:
        for ind in self.archive:
            if (
                ind.fitness.shape == fitness.shape
                and np.all(ind.fitness >= fitness - 1e-10)
                and np.any(ind.fitness > fitness + 1e-10)
            ):
                return True
        return False

    def _remove_dominated(self, fitness: npt.NDArray[np.float64]) -> None:
        # 形状不同就无法判定支配关系，按"不支配"处理并保留原有条目，
        # 与 _is_dominated_by_archive 的判定保持一致（否则会广播报错）。
        self.archive = [
            ind for ind in self.archive
            if ind.fitness.shape != fitness.shape
            or not (np.all(fitness >= ind.fitness - 1e-10)
                    and np.any(fitness > ind.fitness + 1e-10))
        ]

    def _deduplicate(self, fitness: np.ndarray) -> bool:
        if not self.config.deduplicate:
            return False
        for ind in self.archive:
            # 注意这里拿到的是 ndarray 而不是 ArchivedIndividual，
            # 不能再走 ind.is_equal（那是比较两个个体对象）。
            if ind.fitness.shape == fitness.shape and np.allclose(
                    ind.fitness, fitness, atol=self.config.epsilon):
                return True
        return False

    def add(self, individual: ArchivedIndividual) -> bool:
        fitness = individual.fitness
        # 归档内所有个体必须同维：混入不同维度的目标向量无法比较支配关系，
        # 后续的 HV/参考点计算也无法构造齐整数组。
        if self.archive and self.archive[0].fitness.shape != fitness.shape:
            return False
        if self._is_dominated_by_archive(fitness):
            return False
        if self._deduplicate(fitness):
            return False
        self._remove_dominated(fitness)
        self.archive.append(individual)
        if self.config.auto_update_ref:
            self._update_ref_point()
        if len(self.archive) > self.config.max_size:
            self._truncate_by_crowding()
        self._record_hv()
        return True

    def _truncate_by_crowding(self) -> None:
        if len(self.archive) <= 2:
            return
        fitness = self._get_fitness_array()
        n = len(self.archive)
        m = fitness.shape[1]
        for ind in self.archive:
            ind.crowding_distance = 0.0
        for obj_idx in range(m):
            sorted_idx = np.argsort(fitness[:, obj_idx])
            f_min = fitness[sorted_idx[0], obj_idx]
            f_max = fitness[sorted_idx[-1], obj_idx]
            if f_max == f_min:
                continue
            self.archive[sorted_idx[0]].crowding_distance = float('inf')
            self.archive[sorted_idx[-1]].crowding_distance = float('inf')
            for i in range(1, n - 1):
                idx = sorted_idx[i]
                idx_prev = sorted_idx[i - 1]
                idx_next = sorted_idx[i + 1]
                dist = (fitness[idx_next, obj_idx] - fitness[idx_prev, obj_idx]) / (f_max - f_min)
                self.archive[idx].crowding_distance += dist
        # 保留拥挤度大的个体（NSGA-II 的多样性保持）：边界点拥挤度为 inf，
        # 必须留下。原实现按升序取前 max_size，等于专门删掉边界点、留下最
        # 拥挤的个体，与算法目标相反。
        self.archive.sort(key=lambda x: x.crowding_distance, reverse=True)
        self.archive = self.archive[:self.config.max_size]

    def _record_hv(self) -> None:
        if self.hv_calculator and self.archive:
            # 与 _update_ref_point 保持同一套坐标：取负后交给最小化语义的 HV。
            hv = self.hv_calculator.compute_exact(-self._get_fitness_array())
            self.hv_history.append(hv)

    def update(self, population: list[ArchivedIndividual]) -> dict[str, Any]:
        self._generation += 1
        added = 0
        for ind in population:
            if self.add(ind):
                added += 1
        return {
            'generation': self._generation,
            'archive_size': len(self.archive),
            'added': added,
            'hv': self.hv_history[-1] if self.hv_history else 0.0,
            'hv_improvement': self._hv_improvement()
        }

    def _hv_improvement(self, window: int = 10) -> float:
        if len(self.hv_history) < window + 1:
            return 0.0
        recent = self.hv_history[-window:]
        if recent[0] == 0:
            return 0.0
        return (recent[-1] - recent[0]) / recent[0]

    def get_pareto_front(self) -> list[ArchivedIndividual]:
        if not self.archive:
            return []
        fronts = self._fast_non_dominated_sort()
        return fronts[0] if fronts else []

    def _fast_non_dominated_sort(self) -> list[list[ArchivedIndividual]]:
        n = len(self.archive)
        if n == 0:
            return []
        S: list[list[int]] = [[] for _ in range(n)]
        n_dom = [0] * n
        rank = [0] * n
        fronts: list[list[ArchivedIndividual]] = [[]]
        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                if self.archive[p].dominates(self.archive[q]):
                    S[p].append(q)
                elif self.archive[q].dominates(self.archive[p]):
                    n_dom[p] += 1
            if n_dom[p] == 0:
                rank[p] = 0
                fronts[0].append(self.archive[p])
        i = 0
        while i < len(fronts) and fronts[i]:
            next_front = []
            for _p_idx, p_ind in enumerate(fronts[i]):
                p_abs_idx = self.archive.index(p_ind)
                for q in S[p_abs_idx]:
                    n_dom[q] -= 1
                    if n_dom[q] == 0:
                        rank[q] = i + 1
                        next_front.append(self.archive[q])
            i += 1
            if next_front:
                fronts.append(next_front)
        return fronts[:-1] if fronts and not fronts[-1] else fronts

    def get_stats(self) -> dict[str, Any]:
        if not self.archive:
            return {'size': 0, 'hv': 0.0, 'hv_history': [], 'hv_improvement': 0.0, 'objectives': 0}
        fitness = self._get_fitness_array()
        fronts = self._fast_non_dominated_sort()
        return {
            'size': len(self.archive),
            'hv': self.hv_history[-1] if self.hv_history else 0.0,
            'hv_history': self.hv_history[-50:],
            'hv_improvement': self._hv_improvement(),
            'objectives': fitness.shape[1] if len(fitness) > 0 else 0,
            'fronts': len(fronts),
            'front_sizes': [len(f) for f in fronts],
            'fitness_range': {
                'min': fitness.min(axis=0).tolist(),
                'max': fitness.max(axis=0).tolist(),
                'mean': fitness.mean(axis=0).tolist(),
                'std': fitness.std(axis=0).tolist()
            },
            'ref_point': self._ref_point.tolist() if self._ref_point is not None else None
        }

    def check_convergence(self, hv_threshold: float = 1e-4, no_improvement_gens: int = 20) -> tuple[bool, str]:
        if len(self.hv_history) < no_improvement_gens:
            return False, f'历史不足 {no_improvement_gens} 代'
        recent = self.hv_history[-no_improvement_gens:]
        improvements = np.diff(recent)
        max_improvement = np.max(improvements)
        if max_improvement < hv_threshold:
            return True, f'HV 连续 {no_improvement_gens} 代改进 < {hv_threshold:.4f}'
        return False, '未收敛'

    def save(self, path: str) -> None:
        data = {
            'config': {
                'max_size': self.config.max_size,
                'epsilon': self.config.epsilon,
                'hv_ref_point': self.config.hv_ref_point,
                'auto_update_ref': self.config.auto_update_ref,
                'deduplicate': self.config.deduplicate
            },
            'archive': [
                {
                    'expr': str(ind.expr),
                    'fitness': ind.fitness.tolist(),
                    'rank': ind.rank,
                    'crowding_distance': ind.crowding_distance,
                    'generation': ind.generation,
                    'metadata': ind.metadata
                }
                for ind in self.archive
            ],
            'hv_history': self.hv_history,
            'generation': self._generation,
            'ref_point': self._ref_point.tolist() if self._ref_point is not None else None
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open('w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        with Path(path).open(encoding='utf-8') as f:
            data = json.load(f)
        self.config = ArchiveConfig(**data['config'])
        self.archive = []
        for item in data['archive']:
            ind = ArchivedIndividual(
                expr=item['expr'],
                fitness=np.array(item['fitness']),
                rank=item['rank'],
                crowding_distance=item['crowding_distance'],
                generation=item['generation'],
                metadata=item['metadata']
            )
            self.archive.append(ind)
        self.hv_history = data['hv_history']
        self._generation = data['generation']
        if data['ref_point'] is not None:
            self._ref_point = np.array(data['ref_point'])
            self.hv_calculator = HypervolumeCalculator(self._ref_point)

    def __len__(self) -> int:
        return len(self.archive)

    def __bool__(self) -> bool:
        return len(self.archive) > 0


def create_pareto_archive(max_size: int = 1000, ref_point: list[float] | None = None) -> ParetoArchive:
    config = ArchiveConfig(max_size=max_size, hv_ref_point=ref_point)
    return ParetoArchive(config)


__all__ = [
    'ArchiveConfig',
    'ArchivedIndividual',
    'HypervolumeCalculator',
    'ParetoArchive',
    'create_pareto_archive',
]
