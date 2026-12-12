'''GP v2.0 语义感知交叉

基于 Moraglio et al. (2012) 几何语义交叉
语义交叉保持子树语义相似性，在语义空间中进行线性插值
'''

from dataclasses import dataclass

import numpy as np

from ..initialization.heuristic_seeding import ExpressionTree


@dataclass
class SemanticCrossoverConfig:
    '''语义交叉配置'''
    # 语义插值参数
    interpolation_alpha: float = 0.5
    # 语义距离阈值
    semantic_distance_threshold: float = 0.1
    # 最大尝试次数
    max_attempts: int = 10
    # 是否使用几何语义交叉
    use_geometric: bool = True


class SemanticCrossover:
    '''语义感知交叉算子

    几何语义交叉 (Moraglio et al. 2012):
    给定父代 P1, P2 和随机树 R1, R2
    子代 = (P1 * R1) + (P2 * (1 - R1))  其中 R1 在 [0, 1] 之间

    这保证了子代的语义在父代语义的线性组合中
    '''

    def __init__(self, config: SemanticCrossoverConfig | None = None):
        self.config = config or SemanticCrossoverConfig()
        self.random_trees_cache: list[ExpressionTree] = []

    def crossover(self, parent1: ExpressionTree, parent2: ExpressionTree,
                  data: dict[str, np.ndarray]) -> tuple[ExpressionTree, ExpressionTree]:
        '''执行语义交叉

        Args:
            parent1: 父代1
            parent2: 父代2
            data: 评估数据字典

        Returns:
            (child1, child2): 两个子代
        '''
        if self.config.use_geometric:
            return self._geometric_crossover(parent1, parent2, data)
        return self._semantic_interpolation_crossover(parent1, parent2, data)

    def _geometric_crossover(self, parent1: ExpressionTree, parent2: ExpressionTree,
                             data: dict[str, np.ndarray]) -> tuple[ExpressionTree, ExpressionTree]:
        '''几何语义交叉 (Moraglio et al. 2012)

        子代1 = P1 * R + P2 * (1 - R)
        子代2 = P2 * R + P1 * (1 - R)
        其中 R 是随机树，语义值在 [0, 1] 之间
        '''
        # 生成随机树 R，语义在 [0, 1]
        R1 = self._generate_random_tree_semantic_01(data)
        R2 = self._generate_random_tree_semantic_01(data)

        child1 = self._build_geometric_tree(parent1, parent2, R1)
        child2 = self._build_geometric_tree(parent2, parent1, R2)

        return child1, child2

    def _semantic_interpolation_crossover(self, parent1: ExpressionTree, parent2: ExpressionTree,
                                          data: dict[str, np.ndarray]) -> tuple[ExpressionTree, ExpressionTree]:
        '''语义插值交叉

        在语义空间中进行线性插值
        child_semantic = alpha * parent1_semantic + (1 - alpha) * parent2_semantic
        '''
        alpha = self.config.interpolation_alpha

        # 计算父代语义
        sem1 = parent1.evaluate(data)
        sem2 = parent2.evaluate(data)

        # 目标语义
        target_sem1 = alpha * sem1 + (1 - alpha) * sem2
        target_sem2 = (1 - alpha) * sem1 + alpha * sem2

        # 寻找最接近目标语义的表达式树
        child1 = self._find_tree_for_semantic(target_sem1, data)
        child2 = self._find_tree_for_semantic(target_sem2, data)

        return child1, child2

    def _generate_random_tree_semantic_01(self, data: dict[str, np.ndarray]) -> ExpressionTree:
        '''生成语义值在 [0, 1] 范围内的随机树

        使用 sigmoid 包装或直接生成 [0,1] 范围的树
        '''
        del data
        # 简单实现：生成 sigmoid 包装的树
        # sigmoid(x) = 1 / (1 + exp(-x)) 保证输出在 (0, 1)
        inner_tree = self._generate_random_tree(max_depth=3)
        # 包装为 sigmoid
        return ExpressionTree('sigmoid', [inner_tree])

    def _generate_random_tree(self, max_depth: int = 3) -> ExpressionTree:
        '''生成随机表达式树'''
        from ..initialization.heuristic_seeding import RandomTreeGenerator
        return RandomTreeGenerator.generate(max_depth=max_depth, min_depth=1)

    def _build_geometric_tree(self, p1: ExpressionTree, p2: ExpressionTree,
                              r: ExpressionTree) -> ExpressionTree:
        '''构建几何语义交叉树: P1 * R + P2 * (1 - R)'''
        # 1 - R
        one_minus_r = ExpressionTree('sub', [
            ExpressionTree(value=1.0),
            r
        ])
        p1_r = ExpressionTree('mul', [p1, r])
        p2_1mr = ExpressionTree('mul', [p2, one_minus_r])
        return ExpressionTree('add', [p1_r, p2_1mr])

    def _find_tree_for_semantic(self, target_semantic: np.ndarray,
                                data: dict[str, np.ndarray]) -> ExpressionTree:
        '''寻找最接近目标语义的表达式树

        简化实现：从随机树中选择最接近的
        '''
        best_tree = None
        best_dist = float('inf')

        for _ in range(self.config.max_attempts):
            tree = self._generate_random_tree(max_depth=4)
            try:
                sem = tree.evaluate(data)
                if sem.shape == target_semantic.shape:
                    dist = np.mean((sem - target_semantic) ** 2)
                    if dist < best_dist:
                        best_dist = dist
                        best_tree = tree
            except Exception:
                continue

        if best_tree is None:
            # 回退：返回线性组合树
            return ExpressionTree('add', [
                ExpressionTree('mul', [ExpressionTree(value=0.5), ExpressionTree(value=1.0)]),
                ExpressionTree('mul', [ExpressionTree(value=0.5), ExpressionTree(value=1.0)])
            ])

        return best_tree


def create_semantic_crossover(config: SemanticCrossoverConfig | None = None) -> SemanticCrossover:
    '''创建语义交叉算子的工厂函数'''
    return SemanticCrossover(config)


__all__ = [
    'SemanticCrossoverConfig',
    'SemanticCrossover',
    'create_semantic_crossover',
]
