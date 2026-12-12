'''GP v2.0 语义感知变异

基于几何语义变异 (Moraglio et al. 2012)
语义变异在语义空间中进行微小扰动，保持语义邻域
'''

from dataclasses import dataclass

import numpy as np

from ..initialization.heuristic_seeding import ExpressionTree


@dataclass
class SemanticMutationConfig:
    '''语义变异配置'''
    # 变异步长
    mutation_step: float = 0.1
    # 语义邻域半径
    semantic_radius: float = 0.05
    # 最大尝试次数
    max_attempts: int = 20
    # 是否使用几何语义变异
    use_geometric: bool = True
    # 步长自适应
    adaptive_step: bool = True


class SemanticMutation:
    '''语义感知变异算子

    几何语义变异 (Moraglio et al. 2012):
    给定个体 P 和随机树 R1, R2, R3
    变异体 = P + R1 * (R2 - R3)  其中 R1, R2, R3 是随机树

    这在语义空间中产生微小的、可控的扰动
    '''

    def __init__(self, config: SemanticMutationConfig | None = None):
        self.config = config or SemanticMutationConfig()
        self.current_step = self.config.mutation_step

    def mutate(self, individual: ExpressionTree,
               data: dict[str, np.ndarray]) -> ExpressionTree:
        '''执行语义变异

        Args:
            individual: 待变异个体
            data: 评估数据字典

        Returns:
            变异后的个体
        '''
        if self.config.use_geometric:
            return self._geometric_mutation(individual, data)
        return self._semantic_neighborhood_mutation(individual, data)

    def _geometric_mutation(self, individual: ExpressionTree,
                            data: dict[str, np.ndarray]) -> ExpressionTree:
        '''几何语义变异 (Moraglio et al. 2012)

        变异体 = P + R1 * (R2 - R3)
        其中 R1, R2, R3 是随机树，R1 控制步长
        '''
        # 生成三个随机树
        R1 = self._generate_random_tree_semantic(data)
        R2 = self._generate_random_tree_semantic(data)
        R3 = self._generate_random_tree_semantic(data)

        # R2 - R3
        r2_minus_r3 = ExpressionTree('sub', [R2, R3])
        # 用第一棵随机树缩放第二、第三棵随机树的差值
        step = ExpressionTree('mul', [R1, r2_minus_r3])
        # P + step
        return ExpressionTree('add', [individual, step])


    def _semantic_neighborhood_mutation(self, individual: ExpressionTree,
                                        data: dict[str, np.ndarray]) -> ExpressionTree:
        '''语义邻域变异

        在语义空间中寻找邻域内的新点
        target = original + noise, 其中 noise 在语义半径内
        '''
        original_sem = individual.evaluate(data)

        # 生成目标语义：在邻域内随机采样
        noise = np.random.normal(0, self.current_step, size=original_sem.shape)
        target_sem = original_sem + noise

        # 寻找最接近目标语义的树
        return self._find_tree_for_semantic(target_sem, data)


    def _generate_random_tree_semantic(self, data: dict[str, np.ndarray]) -> ExpressionTree:
        '''生成随机语义树'''
        del data
        from ..initialization.heuristic_seeding import RandomTreeGenerator
        return RandomTreeGenerator.generate(max_depth=3, min_depth=1)
        # 可选：归一化语义

    def _find_tree_for_semantic(self, target_semantic: np.ndarray,
                                data: dict[str, np.ndarray]) -> ExpressionTree:
        '''寻找最接近目标语义的表达式树'''
        best_tree = None
        best_dist = float('inf')

        for _ in range(20):
            from ..initialization.heuristic_seeding import RandomTreeGenerator
            tree = RandomTreeGenerator.generate(max_depth=4, min_depth=1)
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
            # 回退：返回原个体
            return ExpressionTree('add', [
                ExpressionTree(value=1.0),
                ExpressionTree(value=0.0)
            ])

        return best_tree

    def adapt_step(self, success_rate: float):
        '''自适应调整步长'''
        if not self.config.adaptive_step:
            return

        if success_rate > 0.3:
            # 成功率高，增加步长
            self.current_step = min(self.current_step * 1.1, 0.5)
        else:
            # 成功率低，减小步长
            self.current_step = max(self.current_step * 0.9, 0.01)


def create_semantic_mutation(config: SemanticMutationConfig | None = None) -> SemanticMutation:
    '''创建语义变异算子的工厂函数'''
    return SemanticMutation(config)


__all__ = [
    'SemanticMutationConfig',
    'SemanticMutation',
    'create_semantic_mutation',
]
