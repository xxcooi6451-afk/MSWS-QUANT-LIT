"""GP v2.0 自适应变异控制器

根据种群多样性、收敛速度、性能指标动态调节变异/交叉/重组概率
"""

import random
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class AdaptiveConfig:
    """自适应控制器配置"""
    # 基础概率
    base_mutation_rate: float = 0.3
    base_crossover_rate: float = 0.4
    base_reproduction_rate: float = 0.3

    # 自适应参数
    min_mutation_rate: float = 0.1
    max_mutation_rate: float = 0.6
    min_crossover_rate: float = 0.2
    max_crossover_rate: float = 0.7

    # 多样性阈值
    diversity_threshold_low: float = 0.1
    diversity_threshold_high: float = 0.5

    # 收敛检测
    convergence_window: int = 10
    convergence_threshold: float = 1e-4

    # 性能历史窗口
    performance_window: int = 20

    # 精英保护
    elite_protection: bool = True
    elite_ratio: float = 0.1

class DiversityMetrics:
    """多样性指标计算"""

    @staticmethod
    def structural_diversity(trees: list[Any]) -> float:
        """计算树结构多样性"""
        if len(trees) < 2:
            return 1.0
        # 简化：基于树大小和深度的多样性
        sizes = [t.get_size() if hasattr(t, 'get_size') else len(str(t)) for t in trees]
        depths = [t.get_depth() if hasattr(t, 'get_depth') else str(t).count('(') for t in trees]
        size_div = np.std(sizes) / (np.mean(sizes) + 1e-6)
        depth_div = np.std(depths) / (np.mean(depths) + 1e-6)
        return float((size_div + depth_div) / 2)

    @staticmethod
    def semantic_diversity(values: list[np.ndarray]) -> float:
        """计算语义多样性（因子值相关性）

        按长度分组后一次性算相关矩阵：原来的双重循环每代要调用 O(n^2) 次
        ``np.corrcoef``（100 个个体 = 4950 次），实测占一轮挖掘 21% 的
        时间。长度不同的因子对在原实现里会让 ``np.corrcoef`` 抛异常并被
        静默跳过，这里保持同样的语义。
        """
        if len(values) < 2:
            return 1.0

        arrays: list[np.ndarray] = []
        by_length: dict[int, list[int]] = {}
        for index, value in enumerate(values):
            array = np.asarray(value, dtype=float)
            arrays.append(array)
            if array.ndim == 1 and array.size > 1:
                by_length.setdefault(array.size, []).append(index)

        # Anything that is not a plain 1-D vector keeps the original
        # pairwise behaviour, so 2-D panels cannot silently change meaning.
        if any(array.ndim != 1 for array in arrays):
            return DiversityMetrics._pairwise_semantic_diversity(values)

        corrs: list[float] = []
        for group in by_length.values():
            if len(group) < 2:
                continue
            matrix = np.vstack([arrays[i] for i in group])
            with np.errstate(invalid="ignore", divide="ignore"):
                corr_matrix = np.corrcoef(matrix)
            upper = np.triu_indices(len(group), k=1)
            pairwise = corr_matrix[upper]
            pairwise = pairwise[~np.isnan(pairwise)]
            if pairwise.size:
                corrs.extend(np.abs(pairwise).tolist())

        if not corrs:
            return 1.0
        # 平均相关性越低，多样性越高
        return float(1.0 - np.mean(corrs))

    @staticmethod
    def _pairwise_semantic_diversity(values: list[np.ndarray]) -> float:
        """Original O(n^2) path, kept for non 1-D / ragged inputs."""
        if len(values) < 2:
            return 1.0
        n = len(values)
        corrs = []
        for i in range(n):
            for j in range(i + 1, n):
                try:
                    if len(values[i]) > 1 and len(values[j]) > 1:
                        corr = np.corrcoef(values[i], values[j])[0, 1]
                        if not np.isnan(corr):
                            corrs.append(abs(corr))
                except Exception:
                    continue
        if not corrs:
            return 1.0
        return float(1.0 - np.mean(corrs))

    @staticmethod
    def fitness_diversity(fitness_values: list[float]) -> float:
        """计算适应度多样性"""
        if len(fitness_values) < 2:
            return 1.0
        return float(np.std(fitness_values) / (np.mean(np.abs(fitness_values)) + 1e-6))

class AdaptiveController:
    """自适应变异控制器"""

    def __init__(self, config: AdaptiveConfig | None = None):
        self.config = config or AdaptiveConfig()

        # 当前概率
        self.mutation_rate = self.config.base_mutation_rate
        self.crossover_rate = self.config.base_crossover_rate
        self.reproduction_rate = self.config.base_reproduction_rate

        # 历史记录
        self.diversity_history: deque[float] = deque(maxlen=self.config.performance_window)
        self.fitness_history: deque[float] = deque(maxlen=self.config.performance_window)
        self.best_fitness_history: deque[float] = deque(maxlen=self.config.convergence_window)
        self.rate_history: deque[dict[str, float]] = deque(maxlen=self.config.performance_window)

        # 性能追踪
        self.generation = 0
        self.stagnation_count = 0
        self.last_improvement_gen = 0

    def update(self, population: list[Any], fitness_values: list[float],
                 factor_values: list[np.ndarray] | None = None) -> dict[str, float]:
        """更新控制器状态并返回当前操作概率"""
        self.generation += 1

        # 计算多样性指标
        struct_div = DiversityMetrics.structural_diversity(population)
        fitness_div = DiversityMetrics.fitness_diversity(fitness_values)

        semantic_div = 1.0
        if factor_values:
            semantic_div = DiversityMetrics.semantic_diversity(factor_values)

        # 综合多样性
        overall_diversity = (struct_div + fitness_div + semantic_div) / 3
        self.diversity_history.append(overall_diversity)

        # 记录适应度
        best_fitness = max(fitness_values) if fitness_values else 0.0
        avg_fitness = np.mean(fitness_values) if fitness_values else 0.0
        self.fitness_history.append(avg_fitness)
        self.best_fitness_history.append(best_fitness)

        # 检测收敛/停滞
        self._detect_stagnation(best_fitness)

        # 自适应调节概率
        self._adapt_rates(overall_diversity, best_fitness, avg_fitness)

        # 记录当前概率
        self.rate_history.append({
            'mutation': self.mutation_rate,
            'crossover': self.crossover_rate,
            'reproduction': self.reproduction_rate
        })

        return {
            'mutation_rate': self.mutation_rate,
            'crossover_rate': self.crossover_rate,
            'reproduction_rate': self.reproduction_rate,
            'diversity': overall_diversity,
            'stagnation': self.stagnation_count
        }

    def _detect_stagnation(self, best_fitness: float) -> None:
        """检测停滞"""
        del best_fitness  # 停滞由历史序列计算，保留旧签名。
        if len(self.best_fitness_history) < self.config.convergence_window:
            return

        recent_best = list(self.best_fitness_history)
        improvement = recent_best[-1] - recent_best[0]

        if improvement < self.config.convergence_threshold:
            self.stagnation_count += 1
        else:
            self.stagnation_count = 0
            self.last_improvement_gen = self.generation

    def _adapt_rates(self, diversity: float, best_fitness: float, avg_fitness: float) -> None:
        """根据多样性和性能自适应调节概率"""
        del best_fitness, avg_fitness  # 当前策略只使用多样性，保留旧签名。
        # 基于多样性调节
        if diversity < self.config.diversity_threshold_low:
            # 多样性低：增加变异，减少交叉
            self.mutation_rate = min(self.mutation_rate * 1.2, self.config.max_mutation_rate)
            self.crossover_rate = max(self.crossover_rate * 0.9, self.config.min_crossover_rate)
        elif diversity > self.config.diversity_threshold_high:
            # 多样性高：减少变异，增加交叉
            self.mutation_rate = max(self.mutation_rate * 0.9, self.config.min_mutation_rate)
            self.crossover_rate = min(self.crossover_rate * 1.1, self.config.max_crossover_rate)

        # 基于停滞调节
        if self.stagnation_count > self.config.convergence_window:
            # 长期停滞：大幅增加变异
            self.mutation_rate = min(self.mutation_rate * 1.5, self.config.max_mutation_rate)
            self.crossover_rate = max(self.crossover_rate * 0.8, self.config.min_crossover_rate)

        # 基于性能改进调节
        if len(self.fitness_history) >= 5:
            recent = list(self.fitness_history)[-5:]
            trend = np.polyfit(range(5), recent, 1)[0]
            if trend < 0:
                # 性能下降：增加探索
                self.mutation_rate = min(self.mutation_rate * 1.1, self.config.max_mutation_rate)
            elif trend > 0.01:
                # 性能快速提升：增加利用
                self.crossover_rate = min(self.crossover_rate * 1.05, self.config.max_crossover_rate)

        # 归一化概率
        total = self.mutation_rate + self.crossover_rate + self.reproduction_rate
        if total > 0:
            self.mutation_rate /= total
            self.crossover_rate /= total
            self.reproduction_rate /= total

    def get_operation(self) -> str:
        """根据当前概率选择操作"""
        r = random.random()
        if r < self.mutation_rate:
            return 'mutation'
        if r < self.mutation_rate + self.crossover_rate:
            return 'crossover'
        return 'reproduction'

    def get_rates(self) -> dict[str, float]:
        """获取当前操作概率"""
        return {
            'mutation': self.mutation_rate,
            'crossover': self.crossover_rate,
            'reproduction': self.reproduction_rate
        }

    def reset(self) -> None:
        """重置控制器"""
        self.mutation_rate = self.config.base_mutation_rate
        self.crossover_rate = self.config.base_crossover_rate
        self.reproduction_rate = self.config.base_reproduction_rate
        self.diversity_history.clear()
        self.fitness_history.clear()
        self.best_fitness_history.clear()
        self.rate_history.clear()
        self.generation = 0
        self.stagnation_count = 0
        self.last_improvement_gen = 0

    def get_state(self) -> dict[str, Any]:
        """获取完整状态"""
        return {
            'generation': self.generation,
            'rates': self.get_rates(),
            'diversity_history': list(self.diversity_history),
            'fitness_history': list(self.fitness_history),
            'best_fitness_history': list(self.best_fitness_history),
            'stagnation_count': self.stagnation_count,
            'last_improvement_gen': self.last_improvement_gen
        }

__all__ = ["AdaptiveConfig", "DiversityMetrics", "AdaptiveController"]
