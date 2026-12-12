"""GP v2.0 Transfer Learning Seeding

Transfer Learning Hot Start: extract frequent subtrees and parameter patterns from historical best factors
"""

import json
import pickle
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..initialization.heuristic_seeding import (
    ExpressionTree,
    HeuristicSeeder,
)


@dataclass
class TransferConfig:
    source_paths: list[str] = field(default_factory=list)
    similarity_threshold: float = 0.8
    top_k_transfer: int = 5
    adaptation_rate: float = 0.3
    cache_dir: str = './cache/transfer'
    # 新增配置
    subtree_min_size: int = 2
    subtree_max_size: int = 6
    subtree_freq_threshold: int = 3
    param_adaptation_rate: float = 0.3
    max_subtrees_per_factor: int = 10
    semantic_similarity_threshold: float = 0.85


class SubtreeExtractor:
    '''高频子树提取器

    从历史最优因子中提取高频子树模式
    '''

    def __init__(self, config: TransferConfig):
        self.config = config
        self.subtree_counter = Counter()
        self.subtree_to_fitness = defaultdict(list)

    def extract_subtrees(self, tree: ExpressionTree, fitness: dict[str, float]) -> list[ExpressionTree]:
        subtrees = []
        self._collect_subtrees(tree, subtrees)

        valid_subtrees = []
        for st in subtrees:
            size = st.get_size()
            if self.config.subtree_min_size <= size <= self.config.subtree_max_size:
                key = self._tree_to_key(st)
                self.subtree_counter[key] += 1
                icir = fitness.get('icir', 0)
                self.subtree_to_fitness[key].append(icir)
                valid_subtrees.append(st)

        return valid_subtrees

    def _collect_subtrees(self, tree: ExpressionTree, collector: list[ExpressionTree]):
        if tree is None:
            return
        collector.append(tree)
        for child in tree.children:
            self._collect_subtrees(child, collector)

    def _tree_to_key(self, tree: ExpressionTree) -> str:
        if tree.value is not None:
            if isinstance(tree.value, (int, float)):
                return "CONST:" + type(tree.value).__name__
            return "FEAT:" + str(tree.value)
        child_keys = [self._tree_to_key(c) for c in tree.children]
        return tree.op + "(" + ",".join(child_keys) + ")"

    def get_frequent_subtrees(self, min_freq: int = None) -> list[tuple[str, int, float]]:
        if min_freq is None:
            min_freq = self.config.subtree_freq_threshold

        frequent = []
        for key, count in self.subtree_counter.items():
            if count >= min_freq:
                avg_fitness = np.mean(self.subtree_to_fitness[key])
                frequent.append((key, count, avg_fitness))

        frequent.sort(key=lambda x: x[1] * x[2], reverse=True)
        return frequent

    def clear(self):
        self.subtree_counter.clear()
        self.subtree_to_fitness.clear()


class ParameterPatternExtractor:
    '''参数模式提取器

    分析历史因子中的常数参数分布，用于指导新因子的参数初始化
    '''

    def __init__(self):
        self.param_distributions = defaultdict(list)
        self.op_param_counts = Counter()

    def analyze(self, tree: ExpressionTree):
        self._collect_params(tree)

    def _collect_params(self, tree: ExpressionTree):
        if tree.value is not None and isinstance(tree.value, (int, float)):
            self.param_distributions[tree.op or 'leaf'].append(float(tree.value))
        for child in tree.children:
            self._collect_params(child)
        if tree.op:
            self.op_param_counts[tree.op] += 1

    def sample_parameter(self, op: str = None) -> float:
        if op and op in self.param_distributions and self.param_distributions[op]:
            params = self.param_distributions[op]
            base = random.choice(params)
            return base * random.uniform(0.8, 1.2)
        return random.choice([1, 2, 3, 5, 10, 20, 0.5, 1.5, 2.0])

    def get_common_params(self, op: str, n: int = 5) -> list[float]:
        if op not in self.param_distributions:
            return []
        params = self.param_distributions[op]
        counter = Counter(params)
        return [p for p, _ in counter.most_common(n)]


class FactorKnowledgeBase:
    def __init__(self, config: TransferConfig):
        self.config = config
        self.factors = []
        self.factor_metadata = []
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.subtree_extractor = SubtreeExtractor(config)
        self.param_extractor = ParameterPatternExtractor()
        self.subtree_cache = {}

    def add_factor(self, tree: ExpressionTree, fitness: dict, metadata: dict):
        self.factors.append(tree)
        meta = {
            'fitness': fitness,
            'metadata': metadata,
            'expression': str(tree)
        }
        self.factor_metadata.append(meta)

        self.subtree_extractor.extract_subtrees(tree, fitness)
        self.param_extractor.analyze(tree)

    def save(self, name: str):
        path = self.cache_dir / (name + '.json')
        data = {
            'factors': [str(f) for f in self.factors],
            'metadata': self.factor_metadata
        }
        with path.open('w', encoding='utf-8') as f:
            json.dump(data, f)

        pkl_path = self.cache_dir / (name + '.pkl')
        with pkl_path.open('wb') as f:
            pickle.dump({
                'factors': self.factors,
                'metadata': self.factor_metadata
            }, f)

    def load(self, name: str) -> bool:
        pkl_path = self.cache_dir / (name + '.pkl')
        if pkl_path.exists():
            with pkl_path.open('rb') as f:
                data = pickle.load(f)
            self.factors = data['factors']
            self.factor_metadata = data['metadata']
            for i, tree in enumerate(self.factors):
                fitness = self.factor_metadata[i].get('fitness', {})
                self.subtree_extractor.extract_subtrees(tree, fitness)
                self.param_extractor.analyze(tree)
            return True

        path = self.cache_dir / (name + '.json')
        if not path.exists():
            return False
        with path.open() as f:
            data = json.load(f)
        self.factor_metadata = data['metadata']
        self.factors = [ExpressionTree(value=expr) for expr in data['factors']]
        for i, tree in enumerate(self.factors):
            fitness = self.factor_metadata[i].get('fitness', {})
            self.subtree_extractor.extract_subtrees(tree, fitness)
            self.param_extractor.analyze(tree)
        return True

    def get_top_k(self, k: int, metric: str = 'icir') -> list[tuple[ExpressionTree, dict]]:
        scored = []
        for i, meta in enumerate(self.factor_metadata):
            fitness = meta['fitness']
            score = fitness.get(metric, 0)
            scored.append((i, score))
        scored.sort(key=lambda x: -x[1])
        return [(self.factors[i], self.factor_metadata[i]) for i, _ in scored[:k]]

    def get_frequent_subtrees(self, top_n: int = 20) -> list[ExpressionTree]:
        frequent = self.subtree_extractor.get_frequent_subtrees()
        subtrees = []
        for key, _count, _avg_fit in frequent[:top_n]:
            if key in self.subtree_cache:
                subtrees.append(self.subtree_cache[key])
        return subtrees

    def get_parameter_patterns(self) -> dict[str, list[float]]:
        patterns = {}
        for op in self.param_extractor.param_distributions:
            patterns[op] = self.param_extractor.get_common_params(op, 10)
        return patterns


class TransferLearningSeeder:
    def __init__(self, config: TransferConfig | None = None):
        self.config = config or TransferConfig()
        self.kb = FactorKnowledgeBase(self.config)
        self.base_seeder = HeuristicSeeder()

    def load_source_knowledge(self, source_name: str) -> bool:
        return self.kb.load(source_name)

    def seed_from_knowledge(
        self,
        population_size: int,
        target_data: dict | None = None
    ) -> list[ExpressionTree]:
        del target_data
        population = []

        if not self.kb.factors:
            return self.base_seeder.generate_population(population_size)

        top_k = min(self.config.top_k_transfer, len(self.kb.factors))
        top_factors = self.kb.get_top_k(top_k)

        for tree, _meta in top_factors:
            population.append(tree)
            if len(population) >= population_size:
                break

        frequent_subtrees = self.kb.get_frequent_subtrees(top_n=20)
        self.kb.get_parameter_patterns()

        while len(population) < population_size:
            if top_factors and random.random() < 0.5:
                base_tree, _ = random.choice(top_factors)
                adapted = self._adapt_factor(base_tree)
                population.append(adapted)
            elif frequent_subtrees and random.random() < 0.3:
                combined = self._combine_subtrees(frequent_subtrees)
                population.append(combined)
            else:
                generated = self._generate_from_patterns(self.kb.get_parameter_patterns())
                population.append(generated)

        random.shuffle(population)
        return population[:population_size]

    def _adapt_factor(self, tree: ExpressionTree) -> ExpressionTree:
        adapted = self._copy_tree(tree)
        self._mutate_constants(adapted, self.config.param_adaptation_rate)
        if random.random() < 0.2:
            self._replace_random_subtree(adapted)
        return adapted

    def _copy_tree(self, tree: ExpressionTree) -> ExpressionTree:
        if tree.value is not None:
            return ExpressionTree(value=tree.value)
        children = [self._copy_tree(c) for c in tree.children]
        return ExpressionTree(op=tree.op, children=children)

    def _mutate_constants(self, tree: ExpressionTree, rate: float = 0.3):
        if (
            tree.value is not None
            and isinstance(tree.value, (int, float))
            and random.random() < rate
        ):
            tree.value *= random.uniform(0.8, 1.2)
        for child in tree.children:
            self._mutate_constants(child, rate)

    def _replace_random_subtree(self, tree: ExpressionTree):
        if not tree.children:
            return
        idx = random.randrange(len(tree.children))
        from ..initialization.heuristic_seeding import RandomTreeGenerator
        tree.children[idx] = RandomTreeGenerator.generate(max_depth=2, min_depth=1)

    def _combine_subtrees(self, subtrees: list[ExpressionTree]) -> ExpressionTree:
        if not subtrees:
            from ..initialization.heuristic_seeding import RandomTreeGenerator
            return RandomTreeGenerator.generate(max_depth=4, min_depth=2)

        num = min(random.randint(2, 4), len(subtrees))
        selected = random.sample(subtrees, num)

        ops = ['add', 'sub', 'mul', 'div']
        combined = selected[0]
        for st in selected[1:]:
            op = random.choice(ops)
            combined = ExpressionTree(op, [combined, st])
        return combined

    def _generate_from_patterns(self, patterns: dict[str, list[float]]) -> ExpressionTree:
        del patterns
        from ..initialization.heuristic_seeding import RandomTreeGenerator
        return RandomTreeGenerator.generate(max_depth=4, min_depth=2)

    def save_knowledge(self, name: str):
        self.kb.save(name)

    def get_transfer_stats(self) -> dict:
        return {
            'total_factors': len(self.kb.factors),
            'metadata_count': len(self.kb.factor_metadata),
            'subtree_patterns': len(self.kb.subtree_extractor.subtree_counter),
            'param_patterns': len(self.kb.param_extractor.param_distributions),
            'config': self.config.__dict__,
        }


def create_transfer_seeder(config=None):
    return TransferLearningSeeder(config)


__all__ = [
    'TransferConfig',
    'FactorKnowledgeBase',
    'TransferLearningSeeder',
    'SubtreeExtractor',
    'ParameterPatternExtractor',
    'create_transfer_seeder',
]
