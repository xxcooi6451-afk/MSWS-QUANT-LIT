"""GP v2.0 主搜索类

整合 NSGA-II、自适应变异、启发式种子、向量化评估
"""

import json
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant.common.reproducibility import TrialLedger
from quant.factors.mining.cancellation import MiningCancelled

from ..evaluation.vectorized_eval import VectorizedConfig, VectorizedEvaluator
from ..initialization.heuristic_seeding import (
    ExpressionTree,
    HeuristicSeeder,
    SeedingConfig,
)

# 导入其他模块
from ..objectives import ObjectiveConfig, ObjectiveFactory
from ..operators.adaptive_controller import AdaptiveConfig, AdaptiveController


@dataclass
class GPv2Config:
    """GP v2.0 搜索配置"""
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
    seeding_config: SeedingConfig | None = None
    adaptive_config: AdaptiveConfig | None = None
    vectorized_config: VectorizedConfig | None = None
    objective_configs: list[ObjectiveConfig] | None = None
    n_jobs: int = -1
    checkpoint_path: str | None = None
    checkpoint_every: int = 5
    resume_from_checkpoint: bool = True
    use_templates: bool = False
    template_names: list[str] | None = None
    dedup_in_search: bool = False
    dedup_threshold: float = 0.9
    # Caller-supplied seeds in the seeder's Lisp dialect, e.g. LLM proposals
    # converted via ``llm_proposer.to_gp_v2_seed``.
    seed_expressions: list[str] | None = None
    use_adaptive_operator_selection: bool = False
    operator_selection_strategy: str = "sab"
    # Early stopping (ported from the standalone services/factor_mining_gp_v2)
    # Both are opt-in: 0 / None keep the previous behaviour.
    time_budget_seconds: float | None = None
    convergence_patience: int = 0
    convergence_min_improvement: float = 1e-4
    convergence_window: int = 0
    # Hypervolume 收敛判据（A1）。同样是 opt-in：0 表示关闭，
    # 且关闭时完全不触发 HV 计算。
    hv_convergence_patience: int = 0
    # 相对改善阈值（默认 1e-4 即 0.01%），避免 HV 绝对量级差异导致误判
    hv_min_improvement: float = 1e-4
    # 跨代 Pareto 归档（A1 的另一半）。opt-in：关闭时不创建归档对象，
    # 行为与历史版本完全一致。
    use_pareto_archive: bool = False
    pareto_archive_max_size: int = 200
    # （μ+λ）存活选择：代际之间保留父代里仍然优秀的个体，而不是每代整体
    # 换血。等评估预算下优于关闭（300x60 合成面板、3 个随机种子实测）：
    # best 持平或更好（seed=11：0.1570 vs 0.1302），种群唯一表达式
    # 60/60 vs 21-24/60，用时相当。代价是"每代"成本翻倍（父代与子代都要
    # 评估），但同等算力下更划算，故默认开启。
    use_environmental_selection: bool = True
    # 面板级截面 IC 搜索目标：使用面板级截面 IC 而非横截面均值的时序 IC
    # 优点：能检出纯截面信号（纯 Alpha 因子）；代价：每代评估成本翻倍
    # 等评估预算下优于关闭（300x60 合成面板、3 个随机种子实测）：
    # best 持平或更好（seed=11：0.1570 vs 0.1302），种群唯一表达式
    # 60/60 vs 21-24/60，用时相当。代价是"每代"成本翻倍（父代与子代都要
    # 评估），但同等算力下更划算，故默认关闭（需显式开启）。
    use_panel_ic: bool = False

    def __post_init__(self):
        if self.seeding_config is None:
            self.seeding_config = SeedingConfig(max_depth=self.max_depth, min_depth=self.min_depth)
        if self.adaptive_config is None:
            self.adaptive_config = AdaptiveConfig()
        if self.vectorized_config is None:
            self.vectorized_config = VectorizedConfig(n_jobs=self.n_jobs)
        if self.objective_configs is None:
            from ..objectives import DEFAULT_MULTI_OBJECTIVE_CONFIGS
            self.objective_configs = DEFAULT_MULTI_OBJECTIVE_CONFIGS

class NSGA2:
    """NSGA-II 多目标优化"""
    def __init__(self, config):
        self.config = config
        self.objectives = ObjectiveFactory.create_multi_objective(config.objective_configs)
    def fast_non_dominated_sort(self, population, fitness_values):
        n = len(population)
        if n == 0:
            return []
        # Convert every objective to "larger is better" and compare the full
        # matrix at once. Strict </> comparisons intentionally preserve the
        # legacy NaN behaviour: NaN is neither better nor worse.
        fitness = np.asarray(fitness_values, dtype=float)
        directions = np.asarray([
            1.0 if obj.direction == 'maximize' else -1.0
            for obj in self.objectives
        ])
        normalised = fitness * directions
        worse = np.any(
            normalised[:, None, :] < normalised[None, :, :], axis=2)
        better = np.any(
            normalised[:, None, :] > normalised[None, :, :], axis=2)
        domination = ~worse & better
        S = [np.flatnonzero(domination[p]).tolist() for p in range(n)]
        n_dom = domination.sum(axis=0).astype(int).tolist()
        fronts = [[]]
        for p in range(n):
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
        # All recorded fronts are non-empty; the old ``fronts[:-1]`` slice
        # silently dropped a single-front result (the common early-generation
        # case) and left the Pareto archive and best-individual list empty.
        return [front for front in fronts if front]
    def _dominates(self, f1, f2):
        better_in_any = False
        for i, (v1, v2) in enumerate(zip(f1, f2, strict=False)):
            obj = self.objectives[i]
            if obj.direction == 'maximize':
                if v1 < v2:
                    return False
                if v1 > v2:
                    better_in_any = True
            else:
                if v1 > v2:
                    return False
                if v1 < v2:
                    better_in_any = True
        return better_in_any
    def crowding_distance(self, front, fitness_values):
        if len(front) <= 2:
            return {idx: float('inf') for idx in front}
        n_obj = len(fitness_values[0])
        distances = dict.fromkeys(front, 0.0)
        for m in range(n_obj):
            sorted_front = sorted(front, key=lambda idx: fitness_values[idx][m])
            distances[sorted_front[0]] = float('inf')
            distances[sorted_front[-1]] = float('inf')
            f_min = fitness_values[sorted_front[0]][m]
            f_max = fitness_values[sorted_front[-1]][m]
            if f_max == f_min:
                continue
            for i in range(1, len(sorted_front) - 1):
                idx = sorted_front[i]
                idx_prev = sorted_front[i-1]
                idx_next = sorted_front[i+1]
                distances[idx] += (fitness_values[idx_next][m] - fitness_values[idx_prev][m]) / (f_max - f_min)
        return distances
    def tournament_selection(self, population, fitness_values, fronts, crowding_dist):
        del fitness_values  # Kept for the existing selection call signature.
        best = None
        for _ in range(self.config.tournament_size):
            idx = random.randrange(len(population))
            if best is None:
                best = idx
            else:
                rank_best = self._get_rank(best, fronts)
                rank_idx = self._get_rank(idx, fronts)
                if (rank_idx < rank_best or (rank_idx == rank_best
                        and crowding_dist.get(idx, 0) > crowding_dist.get(best, 0))):
                    best = idx
        return population[best]
    def _get_rank(self, idx, fronts):
        for rank, front in enumerate(fronts):
            if idx in front:
                return rank
        return len(fronts)

class GeneticOperators:
    def __init__(self, config):
        self.config = config
        self.UNARY_OPS = ['neg', 'abs', 'log', 'sqrt', 'exp', 'sin', 'cos', 'tan', 'cs_rank', 'cs_zscore']
        self.BINARY_OPS = ['add', 'sub', 'mul', 'div', 'pow', 'max', 'min']
        self.ROLLING_OPS = ['ts_mean', 'ts_std', 'ts_max', 'ts_min', 'ts_sum', 'ts_rank', 'ts_delay', 'ts_delta']
        self.FEATURES = ['open', 'high', 'low', 'close', 'volume', 'vwap', 'turnover']
        self.CONSTANTS = [1, 2, 3, 5, 10, 20, 30, 60, 0.5, 1.5, 2.0]
    def mutate(self, tree, rate=0.3):
        if random.random() > rate:
            return tree
        mut_type = random.choice(['point', 'subtree', 'hoist', 'shrink'])
        if mut_type == 'point':
            return self._point_mutation(tree)
        if mut_type == 'subtree':
            return self._subtree_mutation(tree)
        if mut_type == 'hoist':
            return self._hoist_mutation(tree)
        return self._shrink_mutation(tree)
    def _point_mutation(self, tree):
        nodes = self._collect_nodes(tree)
        if not nodes:
            return tree
        node = random.choice(nodes)
        if node.value is not None:
            if isinstance(node.value, str):
                node.value = random.choice(self.FEATURES)
            else:
                node.value = random.choice(self.CONSTANTS)
        else:
            if len(node.children) == 1:
                node.op = random.choice(self.UNARY_OPS + [f'{op}_{w}' for op in self.ROLLING_OPS for w in [5,10,20,30,60]])
            else:
                node.op = random.choice(self.BINARY_OPS)
        return tree
    def _subtree_mutation(self, tree):
        nodes = self._collect_nodes(tree)
        if len(nodes) <= 1:
            return tree
        node = random.choice(nodes[1:])
        new_subtree = self._generate_random_subtree(max_depth=3)
        self._replace_node(tree, node, new_subtree)
        return tree
    def _hoist_mutation(self, tree):
        nodes = self._collect_nodes(tree)
        if len(nodes) <= 1:
            return tree
        return random.choice(nodes[1:])
    def _shrink_mutation(self, tree):
        nodes = self._collect_nodes(tree)
        internal_nodes = [n for n in nodes if n.children]
        if not internal_nodes:
            return tree
        node = random.choice(internal_nodes)
        child = random.choice(node.children)
        self._replace_node(tree, node, child)
        return tree
    def crossover(self, parent1, parent2, rate=0.7):
        if random.random() > rate:
            return parent1, parent2
        nodes1 = self._collect_nodes(parent1)
        nodes2 = self._collect_nodes(parent2)
        if not nodes1 or not nodes2:
            return parent1, parent2
        node1 = random.choice(nodes1)
        node2 = random.choice(nodes2)
        node1_copy = self._copy_tree(node1)
        node2_copy = self._copy_tree(node2)
        self._replace_node(parent1, node1, node2_copy)
        self._replace_node(parent2, node2, node1_copy)
        return parent1, parent2
    def _collect_nodes(self, tree):
        nodes = [tree]
        for child in tree.children:
            nodes.extend(self._collect_nodes(child))
        return nodes
    def _copy_tree(self, tree):
        if tree.value is not None:
            return ExpressionTree(value=tree.value)
        children = [self._copy_tree(c) for c in tree.children]
        return ExpressionTree(op=tree.op, children=children)
    def _replace_node(self, root, target, replacement):
        if root is target:
            return replacement
        for i, child in enumerate(root.children):
            if child is target:
                root.children[i] = replacement
                return None
            self._replace_node(child, target, replacement)
        return None
    def _generate_random_subtree(self, max_depth=3):
        if max_depth <= 0:
            return ExpressionTree(value=random.choice(self.FEATURES + self.CONSTANTS))
        op_type = random.choice(['unary', 'binary', 'rolling', 'leaf'])
        if op_type == 'leaf':
            return ExpressionTree(value=random.choice(self.FEATURES + self.CONSTANTS))
        if op_type == 'unary':
            op = random.choice(self.UNARY_OPS)
            return ExpressionTree(op=op, children=[self._generate_random_subtree(max_depth-1)])
        if op_type == 'binary':
            op = random.choice(self.BINARY_OPS)
            return ExpressionTree(op=op, children=[self._generate_random_subtree(max_depth-1), self._generate_random_subtree(max_depth-1)])
        op = random.choice(self.ROLLING_OPS)
        window = random.choice([5, 10, 20, 30, 60])
        return ExpressionTree(op=f'{op}_{window}', children=[self._generate_random_subtree(max_depth-1)])
    def reproduce(self, tree):
        return self._copy_tree(tree)

class GPv2Search:
    """GP v2.0 主搜索类"""
    def __init__(self, config=None):
        self.config = config or GPv2Config()
        seed_exprs = self._build_seed_expressions()
        self.seeder = HeuristicSeeder(
            self.config.seeding_config, seed_expressions=seed_exprs)
        self.adaptive_controller = AdaptiveController(self.config.adaptive_config)
        self.evaluator = VectorizedEvaluator(self.config.vectorized_config)
        self.nsga2 = NSGA2(self.config)
        self.operators = GeneticOperators(self.config)
        self.population = []
        self.fitness_values = []
        self.generation = 0
        self.best_individuals = []
        self.pareto_front = []
        self.history = []
        self.start_time = 0
        self._last_factor_values = None
        #: Factor values produced by the most recent ``_evaluate_population``.
        #: Reused by the diversity update instead of evaluating twice.
        self._evaluated_factor_values: list[np.ndarray | None] | None = None
        #: Optional ``callable(generation, max_generations)`` used to report
        #: progress to a caller (e.g. the HTTP task manager).  None = no-op.
        self.progress_callback: Callable[[int, int], None] | None = None
        # Reward-driven operator selection (Phase 3 "自适应算子选择").
        # None keeps the legacy scalar-probability controller.
        self.operator_manager = None
        if getattr(self.config, 'use_adaptive_operator_selection', False):
            try:
                from ..operators.adaptive_operator_selector import (
                    GeneticOperatorManager,
                )
                self.operator_manager = GeneticOperatorManager()
                self.operator_manager.selector.strategy = str(
                    getattr(self.config, 'operator_selection_strategy', 'sab'))
            except Exception:
                self.operator_manager = None
        self._op_usage = {}
        # Early-stopping state (time budget + convergence detection)
        self._best_fitness_history = []
        self._best_ever = float("-inf")
        self._convergence_stagnation = 0
        self._hv_best = float("-inf")
        self._hv_stagnation = 0
        # 跨代 Pareto 归档（opt-in）。默认 None，此时所有归档相关路径短路。
        self.pareto_archive = None
        self.trial_ledger = TrialLedger("gp_v2_search")
        if getattr(self.config, "use_pareto_archive", False):
            try:
                from ..core import ArchiveConfig, ParetoArchive

                self.pareto_archive = ParetoArchive(ArchiveConfig(
                    max_size=int(self.config.pareto_archive_max_size)))
            except Exception:
                self.pareto_archive = None
        self.stop_reason = None

    def _build_seed_expressions(self):
        """Collect Lisp seeds from registry templates and caller-supplied seeds.

        Returns None when neither source yields anything, so the seeder falls
        back to its built-in libraries.
        """
        seeds: list[str] = []
        if getattr(self.config, 'use_templates', False):
            try:
                from quant.factors.mining.factor_library.template_bridge import (
                    templates_to_lisp,
                )
                mapping = templates_to_lisp(
                    getattr(self.config, 'template_names', None))
                seeds.extend(str(expr) for expr in mapping.values())
            except Exception:
                pass
        seeds.extend(
            str(expr) for expr in (getattr(self.config, 'seed_expressions', None) or [])
        )
        return seeds or None

    def _build_template_seeds(self):
        """Deprecated alias for :meth:`_build_seed_expressions`."""
        return self._build_seed_expressions()

    def _restore_or_seed_population(self) -> int:
        """Restore a checkpoint when configured, otherwise seed the population."""
        if (self.config.resume_from_checkpoint
                and self.config.checkpoint_path
                and self._load_checkpoint()):
            return self.generation + 1
        self.population = self.seeder.generate_population(self.config.population_size)
        return 0

    def fit(self, factor_panel, returns_panel):
        self.start_time = time.time()
        self.evaluator.set_data(factor_panel, returns_panel)
        start_gen = self._restore_or_seed_population()
        best_prev = None
        reuse_survivor_evaluation = False
        for gen in range(start_gen, self.config.max_generations):
            self.generation = gen
            gen_start = time.time()
            factor_data = (
                None if getattr(self.config, 'use_panel_ic', False)
                else self._get_factor_data()
            )
            if not reuse_survivor_evaluation:
                self.fitness_values = self._evaluate_population(factor_data)
            self._track_convergence()
            # Credit the operators used last generation with the fitness change
            # they produced (reward-driven operator selection).
            best_prev = self._credit_operators(self.fitness_values, best_prev)
            fronts = self.nsga2.fast_non_dominated_sort(self.population, self.fitness_values)
            self._capture_pareto_front(fronts[0] if fronts else [])
            crowding_dist = {}
            for front in fronts:
                crowding_dist.update(self.nsga2.crowding_distance(front, self.fitness_values))
            self._update_best(fronts[0] if fronts else [])
            factor_values_list = self._population_factor_values()
            self._last_factor_values = factor_values_list
            adaptive_info = self.adaptive_controller.update(self.population, [f[0] for f in self.fitness_values], factor_values_list)
            new_population, new_fitness, new_values = self._advance_population(
                self.population, self.fitness_values, factor_values_list,
                fronts, crowding_dist, adaptive_info, factor_data)
            self.population = new_population
            reuse_survivor_evaluation = new_fitness is not None
            if new_fitness is not None:
                self.fitness_values = new_fitness
                self._evaluated_factor_values = new_values
            gen_time = time.time() - gen_start
            self.history.append({'generation': gen, 'best_fitness': max(f[0] for f in self.fitness_values) if self.fitness_values else 0, 'avg_fitness': np.mean([f[0] for f in self.fitness_values]) if self.fitness_values else 0, 'fronts': len(fronts), 'pop_size': len(self.population), 'adaptive_rates': adaptive_info, 'gen_time': gen_time})
            self._maybe_save_checkpoint(gen)
            self._notify_progress(gen)
            if self._should_stop():
                break
        self._maybe_save_checkpoint(self.generation, force=True)
        return self.best_individuals

    def _track_convergence(self):
        """Update best-so-far and bounded convergence history for this generation."""
        if not self.fitness_values:
            return
        gen_best = max(f[0] for f in self.fitness_values)
        self._best_fitness_history.append(gen_best)
        cap = max(10, int(self.config.convergence_window))
        if len(self._best_fitness_history) > cap:
            self._best_fitness_history.pop(0)
        if gen_best > self._best_ever + self.config.convergence_min_improvement:
            self._best_ever = gen_best
            self._convergence_stagnation = 0
        else:
            self._convergence_stagnation += 1

    def _credit_operators(self, fitness_values, best_prev):
        """Reward last generation's operators with the fitness change they made.

        Returns the new best-so-far fitness, carried into the next generation.
        """
        if self.operator_manager is None or not fitness_values:
            return best_prev
        best_now = max(f[0] for f in fitness_values)
        if best_prev is not None:
            improvement = best_now - best_prev
            for op, uses in self._op_usage.items():
                if uses:
                    self.operator_manager.reward_operation(op, improvement)
        self._op_usage = {}
        return best_now

    def _notify_progress(self, generation: int) -> None:
        """Report ``(generation, max_generations)`` to the optional callback.

        Ordinary observer failures are logged and ignored. Cooperative
        cancellation is control flow and must stop the search.
        """
        callback = self.progress_callback
        if callback is None:
            return
        try:
            callback(generation, int(self.config.max_generations))
        except MiningCancelled:
            raise
        except Exception:  # pragma: no cover - observer must never break search
            logging.getLogger(__name__).warning(
                "progress callback failed at generation %s", generation,
                exc_info=True)

    # ---------------------------------------------------------- checkpointing
    def _maybe_save_checkpoint(self, gen: int, force: bool = False):
        if not self.config.checkpoint_path:
            return
        every = max(1, int(self.config.checkpoint_every or 1))
        if not force and (gen + 1) % every != 0:
            return
        self._save_checkpoint()

    def _save_checkpoint(self):
        """Persist population, best individuals and progress to JSON."""
        try:
            path = Path(self.config.checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "generation": self.generation,
                "population": [str(ind) for ind in self.population],
                "fitness_values": [list(map(float, fv))
                                   for fv in self.fitness_values],
                "best_individuals": [
                    {"expression": str(ind),
                     "fitness": list(map(float, fit))}
                    for ind, fit in self.best_individuals
                ],
                "pareto_front": self.pareto_front,
                "history": self.history[-200:],
                "trial_ledger": self.trial_ledger.to_dict(),
                "saved_at": time.time(),
            }
            tmp = path.with_name(f"{path.name}.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
            tmp.replace(path)
            if self.pareto_archive is not None:
                # 归档单独落一个文件，保持既有 payload 结构向后兼容
                self.pareto_archive.save(f"{path}.archive.json")
        except Exception:
            pass

    def _load_checkpoint(self) -> bool:
        """Restore state from a checkpoint file. Returns True on success."""
        try:
            raw_path = self.config.checkpoint_path
            if not raw_path:
                return False
            path = Path(raw_path)
            if not path.exists():
                return False
            with path.open(encoding="utf-8") as fh:
                payload = json.load(fh)
            if not payload.get("version"):
                return False
            population = []
            for expr in payload.get("population", []):
                try:
                    population.append(ExpressionTree.from_lisp(expr))
                except Exception:
                    continue
            if not population:
                return False
            self.population = population
            self.generation = int(payload.get("generation", 0))
            self.best_individuals = [
                (ExpressionTree.from_lisp(item["expression"]),
                 list(item.get("fitness", [])))
                for item in payload.get("best_individuals", [])
            ]
            self.pareto_front = list(payload.get("pareto_front", []))
            self.history = payload.get("history", [])
            if payload.get("trial_ledger"):
                self.trial_ledger = TrialLedger.from_dict(payload["trial_ledger"])
            if self.pareto_archive is not None:
                try:
                    archive_path = Path(f"{path}.archive.json")
                    if archive_path.exists():
                        self.pareto_archive.load(str(archive_path))
                except Exception:
                    # 归档恢复失败不影响主 checkpoint，降级为无归档
                    self.pareto_archive = None
        except Exception:
            return False
        else:
            return True

    def clear_checkpoint(self):
        try:
            if not self.config.checkpoint_path:
                return
            path = Path(self.config.checkpoint_path)
            if path.exists():
                path.unlink()
        except Exception:
            pass

    def _get_factor_data(self):
        """搜索使用的特征字典（横截面均值序列）。

        真实成交量取自 ``self._raw_panel``；若未注入，会退化成
        ``volume = close``、``turnover ≈ 1``、``open/vwap = close`` 的合成特征，
        相当于只在一条序列上搜索。注入入口见 :meth:`set_raw_panel`。
        """
        # Return feature dict for ExpressionTree evaluation
        # Use mean across assets for each feature
        factor_panel = self.evaluator._factor_panel
        common_assets = self.evaluator._common_assets

        # Get close prices (dates x assets)
        close_panel = factor_panel[common_assets]
        close_mean = close_panel.mean(axis=1).values

        # Get volume if available in original panel data
        volume_mean = close_mean  # default fallback
        if (hasattr(self, '_raw_panel') and isinstance(self._raw_panel, dict)
                and 'volume' in self._raw_panel):
            vol_panel = self._raw_panel['volume'].reindex(index=close_panel.index, columns=common_assets)
            volume_mean = vol_panel.mean(axis=1).values

        return {
            'close': close_mean,
            'volume': volume_mean,
            'open': close_mean,
            'high': close_mean * 1.01,  # synthetic high
            'low': close_mean * 0.99,   # synthetic low
            'vwap': close_mean,
            'turnover': volume_mean / (close_mean + 1e-8),  # synthetic turnover
        }

    def _get_factor_panel(self):
        """搜索使用的完整面板数据（日期 x 资产），用于面板级截面 IC 计算。

        与 ``_get_factor_data`` 不同，此方法返回完整的 (n_dates, n_assets) 面板，
        而非横截面均值序列。面板模式只接受真实字段，不创建空 OHLC 或合成
        vwap/turnover；缺失字段属于任务级数据契约错误，不能退成零分候选。
        """
        if not hasattr(self, '_raw_panel') or not isinstance(self._raw_panel, dict):
            raise ValueError(
                "Panel IC mode requires a raw panel dict; call set_raw_panel() first"
            )
        required = ('close', 'volume', 'open', 'high', 'low', 'vwap', 'turnover')
        missing = [
            name for name in required
            if not isinstance(self._raw_panel.get(name), pd.DataFrame)
        ]
        if missing:
            raise ValueError(
                "Panel IC mode is missing raw feature panels: " + ", ".join(missing)
            )

        common_dates = self.evaluator._common_dates
        common_assets = self.evaluator._common_assets
        if common_dates is None or common_assets is None:
            raise ValueError("Panel IC mode requires aligned factor and return panels")

        aligned = {}
        for name in required:
            feature = self._raw_panel[name].reindex(
                index=common_dates, columns=common_assets
            )
            values = feature.to_numpy(dtype=float)
            if values.size == 0 or not np.isfinite(values).any():
                raise ValueError(
                    f"Raw feature panel '{name}' has no finite values after alignment"
                )
            aligned[name] = feature
        return aligned

    def set_raw_panel(self, panel) -> None:
        """注入原始多特征面板（close/volume/open/high/low/vwap）。

        ``GPv2UnifiedSearch._build_searcher`` 此前没有把面板转交给内部的
        ``GPv2Search``，导致线上搜索的 ``_raw_panel`` 恒为缺失：``volume``
        退化成 ``close``、``turnover`` 恒为 1、``open/vwap`` 也等于 ``close``
        ——7 个特征实际只有 1 条真实序列。2026-11-17 修复。
        """
        self._raw_panel = panel

    @staticmethod
    def _evaluation_key(ind) -> str:
        """Use the shared AST identity for real trees, preserving test doubles."""
        if isinstance(ind, ExpressionTree):
            from quant.factors.mining.canonical import (
                UnsupportedOperatorError,
                canonicalize_gp_v2_lisp,
            )

            try:
                return canonicalize_gp_v2_lisp(str(ind))
            except UnsupportedOperatorError:
                # Legacy-only GP operators remain evaluable, but cannot enter
                # the shared candidate adapter or claim canonical deduplication.
                return str(ind)
        return str(ind)

    def _evaluate_population(self, factor_data=None):
        """Evaluate every individual once and keep the values for reuse.

        The factor values are needed twice per generation - once for the
        objectives and once for the diversity update - and re-evaluating the
        whole population for the second use was doubling the work of the
        hottest part of the search.  They are cached here instead.  Duplicate
        expressions within this batch share one evaluation; the memo is local
        so later batches always use fresh data and bounded memory.
        """
        if getattr(self.config, 'use_panel_ic', False):
            return self._evaluate_population_panel()

        fitness_list = []
        if factor_data is None:
            factor_data = self._get_factor_data()
        # Use mean across assets for returns to match factor_values shape
        returns_mean = self.evaluator._returns_values.mean(axis=1) if self.evaluator._returns_values is not None else None
        evaluated: list[np.ndarray | None] = []
        memo = {}
        for ind in self.population:
            try:
                key = self._evaluation_key(ind)
                cached = memo.get(key)
                if cached is not None:
                    fitness, factor_values = cached
                    fitness_list.append(list(fitness))
                    evaluated.append(factor_values)
                    continue
                factor_values = ind.evaluate(factor_data)
                fitness = [obj.compute(factor_values, returns_mean) for obj in self.nsga2.objectives]
                fitness_list.append(fitness)
                evaluated.append(factor_values)
                memo[key] = (fitness, factor_values)
                self._record_trial(ind, fitness, "ok")
            except Exception:
                fitness_list.append([0.0] * len(self.nsga2.objectives))
                evaluated.append(None)
                self._record_trial(ind, None, "error")
        self._evaluated_factor_values = evaluated
        return fitness_list

    @staticmethod
    def _evaluate_panel_fitness(ind, factor_data, returns_values):
        factor_panel_vals = np.asarray(ind.evaluate(factor_data), dtype=float)
        if factor_panel_vals.shape != returns_values.shape:
            raise ValueError(
                "Factor and return panels must have identical aligned shapes"
            )

        from quant.factors.mining.gp_v2.evaluation import fast_metrics as fm

        ic_series = fm.rank_ic_series_panel(factor_panel_vals, returns_values)
        valid_ic = ic_series[np.isfinite(ic_series)]
        if len(valid_ic) > 2:
            ic_mean = float(np.mean(valid_ic))
            ic_std = float(np.std(valid_ic))
            icir = ic_mean / ic_std if ic_std > 1e-12 else 0.0
        else:
            icir = 0.0

        stability = 0.0
        if len(valid_ic) > 10:
            rolling_std = pd.Series(valid_ic).rolling(60, min_periods=10).std()
            rolling_std_mean = rolling_std.mean()
            stability = (
                float(1.0 / (1.0 + rolling_std_mean))
                if not np.isnan(rolling_std_mean)
                else 0.0
            )

        decay = 0.0
        if len(valid_ic) > 1:
            max_lag = min(60, len(valid_ic) - 1)
            if max_lag > 1:
                lag_ics = []
                for lag in range(1, max_lag + 1):
                    ic = fm.rank_ic_series_panel(
                        factor_panel_vals[:-lag],
                        returns_values[lag:],
                        min_periods=10,
                    )
                    valid = ic[~np.isnan(ic)]
                    lag_ics.append(
                        float(np.mean(valid)) if len(valid) >= 10 else 0.0
                    )
                if lag_ics and lag_ics[0] != 0:
                    arr = np.clip(np.array(lag_ics) / lag_ics[0], 0, 1)
                    decay = float(np.trapezoid(arr) / len(arr))

        turnover = 0.0
        if len(factor_panel_vals) > 1:
            ranked = fm._rank_rows(factor_panel_vals)
            corr = fm.rowwise_corr(ranked[:-1], ranked[1:], min_periods=10)
            valid = corr[~np.isnan(corr)]
            if len(valid) > 0:
                turnover = float(np.mean(1.0 - valid))

        return [icir, stability, decay, turnover], factor_panel_vals

    def _evaluate_population_panel(self):
        """在对齐的日期×股票面板上计算逐日 Spearman Rank IC。

        适应度固定为 ``[ICIR, stability, decay, turnover]``，方向依次为
        ``[maximize, maximize, maximize, minimize]``。表达式只能消费
        ``_get_factor_panel`` 校验过的原始 OHLCV/vwap/turnover 面板。
        """
        factor_data = self._get_factor_panel()
        returns_panel = self.evaluator._returns_panel.reindex(
            index=self.evaluator._common_dates,
            columns=self.evaluator._common_assets,
        )
        returns_values = returns_panel.to_numpy(dtype=float)

        fitness_list = []
        evaluated: list[np.ndarray | None] = []
        memo = {}

        for ind in self.population:
            try:
                key = self._evaluation_key(ind)
                cached = memo.get(key)
                if cached is not None:
                    fitness, factor_panel_vals = cached
                    fitness_list.append(list(fitness))
                    evaluated.append(factor_panel_vals)
                    continue
                fitness, factor_panel_vals = self._evaluate_panel_fitness(
                    ind, factor_data, returns_values
                )
                fitness_list.append(fitness)
                evaluated.append(factor_panel_vals)
                memo[key] = (fitness, factor_panel_vals)
                self._record_trial(ind, fitness, "ok")
            except Exception as e:
                logging.getLogger(__name__).warning(f"Panel evaluation failed for {ind}: {e}")
                fitness_list.append([0.0] * 4)
                evaluated.append(None)
                self._record_trial(ind, None, "error")

        self._evaluated_factor_values = evaluated
        return fitness_list

    def _record_trial(self, individual, fitness, status: str) -> None:
        """Append every actual evaluation to the run's statistical family."""
        p_value = None
        if fitness and getattr(self.config, 'use_panel_ic', False):
            from ..statistics.multiple_testing import p_value_from_icir
            p_value = p_value_from_icir(
                float(fitness[0]),
                len(self.evaluator._common_dates)
                if self.evaluator._common_dates is not None else 0,
            )
        self.trial_ledger.record(
            str(individual),
            {
                "metric": (
                    "panel_rank_ic"
                    if getattr(self.config, 'use_panel_ic', False)
                    else "mean_proxy"
                )
            },
            source="gp_v2",
            p_value=p_value,
            status=status,
        )

    def _population_factor_values(self) -> list[np.ndarray]:
        """Factor values for the current population, reusing the last run.

        Individuals whose evaluation failed are re-evaluated, which keeps the
        previous behaviour for broken expressions.
        """
        cached = getattr(self, "_evaluated_factor_values", None)
        use_panel_ic = getattr(self.config, 'use_panel_ic', False)
        if cached is None or len(cached) != len(self.population):
            factor_data = (
                self._get_factor_panel() if use_panel_ic
                else self._get_factor_data()
            )
            return [ind.evaluate(factor_data) for ind in self.population]

        factor_data = None
        values_out: list[np.ndarray] = []
        for ind, values in zip(self.population, cached, strict=False):
            if values is None:
                if factor_data is None:
                    factor_data = (
                        self._get_factor_panel() if use_panel_ic
                        else self._get_factor_data()
                    )
                values = ind.evaluate(factor_data)
            values_out.append(values)
        return values_out
    def _update_best(self, front):
        for idx in front:
            if idx < len(self.population) and idx < len(self.fitness_values):
                ind = self.population[idx]
                fitness = self.fitness_values[idx]
                exists = any(str(ind) == str(b[0]) for b in self.best_individuals)
                if not exists:
                    self.best_individuals.append((ind, fitness))
        if len(self.best_individuals) > 50:
            self.best_individuals.sort(key=lambda x: x[1][0], reverse=True)
            self.best_individuals = self.best_individuals[:50]

    def _capture_pareto_front(self, front):
        """Snapshot the current first front as plain dicts (JSON-safe).

        同时把这一代的前沿并入跨代归档（归档关闭时为空操作），因此主循环
        不需要为此增加调用点。
        """
        captured = []
        for idx in front:
            if idx < len(self.population) and idx < len(self.fitness_values):
                ind = self.population[idx]
                fitness = [float(v) for v in self.fitness_values[idx]]
                captured.append({
                    "expression": str(ind),
                    "fitness": fitness,
                    "icir": fitness[0] if len(fitness) > 0 else 0.0,
                    "stability": fitness[1] if len(fitness) > 1 else 0.0,
                    "decay": fitness[2] if len(fitness) > 2 else 0.0,
                    "turnover": fitness[3] if len(fitness) > 3 else 1.0,
                    "generation": self.generation,
                })
        self.pareto_front = captured
        self._update_pareto_archive()
        return captured

    def get_pareto_front(self):
        """Return the most recent generation's non-dominated front."""
        return list(self.pareto_front)

    def compute_pareto_hypervolume(self) -> float | None:
        """当前 Pareto 前沿的 Hypervolume；不适用时返回 None。

        两个必要约束：

        * ``HypervolumeCalculator`` 只按最小化语义实现（参考点须比所有点更
          差），而 GPv2 的目标方向是混合的（默认 4 目标里 Turnover 是
          minimize），所以先按 ``objective_configs`` 逐维归一化。
        * 只对 2-5 个目标返回确定性结果（HSO 精确算法）。更高维在
          ``HypervolumeCalculator`` 里只有蒙特卡洛近似，故返回 None。

        任何异常都返回 None，绝不影响主搜索；只在
        ``GPv2Config.hv_convergence_patience`` 打开时才会被调用。
        """
        front = self.pareto_front
        if not front:
            return None
        try:
            from ..core import HypervolumeCalculator

            fitness = np.asarray([p["fitness"] for p in front], dtype=float)
            if fitness.ndim != 2 or fitness.shape[0] == 0:
                return None
            if not 2 <= fitness.shape[1] <= HypervolumeCalculator.EXACT_MAX_OBJECTIVES:
                return None
            maximize = self._maximize_mask(fitness.shape[1])
            points = np.where(maximize, -fitness, fitness)
            ref_point = points.max(axis=0) + 1e-6
            return float(HypervolumeCalculator(ref_point).compute_exact(points))
        except Exception:
            return None

    def _maximize_mask(self, n_obj: int) -> np.ndarray:
        """逐维标注目标是否为 maximize。

        以 NSGA2 已解析出的 objective 对象为准（方向由目标类定义），
        依次回退到 ``objective_configs.objective_type`` 和 maximize。
        """
        objectives = getattr(getattr(self, "nsga2", None), "objectives", None) or []
        configs = getattr(self.config, "objective_configs", None) or []
        mask = []
        for i in range(n_obj):
            direction = ""
            if i < len(objectives):
                direction = str(getattr(objectives[i], "direction", "") or "")
            if not direction and i < len(configs):
                direction = str(getattr(configs[i], "objective_type", "") or "")
            mask.append(direction != "minimize")
        return np.asarray(mask, dtype=bool)

    def _update_pareto_archive(self):
        """把当前代的第一前沿并入跨代归档（opt-in，异常安全）。

        归档的价值在于跨代累积与 checkpoint 续跑：``self.pareto_front`` 只
        保留最新一代，而归档会持续保留历史上出现过的非支配个体。
        """
        archive = self.pareto_archive
        if archive is None or not self.pareto_front:
            return
        try:
            from ..core import ArchivedIndividual

            # 归档内部只认「越大越好」一种语义（ArchivedIndividual.dominates
            # 与 HV 记录都按此实现），而 GPv2 的目标方向是混合的，所以先把
            # minimize 目标取负归一，读回时再还原。
            n_obj = len(self.pareto_front[0]["fitness"])
            maximize = self._maximize_mask(n_obj)
            individuals = []
            for item in self.pareto_front:
                fitness = np.asarray(item["fitness"], dtype=float)
                individuals.append(ArchivedIndividual(
                    expr=str(item.get("expression", "")),
                    fitness=np.where(maximize, fitness, -fitness),
                    generation=int(item.get("generation", self.generation)),
                ))
            archive.update(individuals)
        except Exception:
            pass

    def get_archived_pareto_front(self):
        """跨代累积的归档前沿；未开启归档时退化为当前代前沿。"""
        archive = self.pareto_archive
        if archive is None:
            return self.get_pareto_front()
        front = []
        for ind in archive.get_pareto_front():
            fitness = np.asarray(ind.fitness, dtype=float)
            maximize = self._maximize_mask(len(fitness))
            # 还原成原始目标方向后再对外返回
            front.append({
                "expression": str(ind.expr),
                "fitness": [float(v) for v in np.where(maximize, fitness, -fitness)],
                "generation": int(ind.generation),
            })
        return front

    def _dedup_elites(self, indices):
        """Drop elites highly correlated with a better-scoring peer.

        Uses the gp_v2 orthogonalization helper so the dependency stays inside
        the core package. Best-effort: any failure returns the input unchanged.
        """
        values = self._last_factor_values
        if not values:
            return indices
        cols = []
        valid = []
        for idx in indices:
            if idx >= len(values):
                continue
            v = np.asarray(values[idx], dtype=float)
            if v.ndim != 1 or np.isfinite(v).sum() < 2:
                continue
            cols.append(v)
            valid.append(idx)
        if len(cols) < 2:
            return indices
        try:
            from ..orthogonalization import remove_redundant_factors
            n = min(len(c) for c in cols)
            mat = np.column_stack([np.nan_to_num(c[:n], nan=0.0) for c in cols])
            scores = np.array([
                self.fitness_values[i][0] if i < len(self.fitness_values) else 0.0
                for i in valid
            ], dtype=float)
            _, kept_local = remove_redundant_factors(
                mat, threshold=self.config.dedup_threshold,
                keep_best=True, scoring=scores)
            kept = [valid[j] for j in kept_local]
            order = {idx: k for k, idx in enumerate(indices)}
            return sorted(kept, key=lambda x: order.get(x, 10 ** 9))
        except Exception:
            return indices

    def _select_operation(self) -> str:
        """Pick the next variation operator ('crossover'/'mutation'/other).

        Kept as an overridable seam. When reward-driven operator selection is
        enabled the choice comes from the adaptive operator selector and usage
        is recorded so ``fit`` can credit the observed fitness change;
        otherwise it delegates to the adaptive controller.
        """
        if self.operator_manager is not None:
            try:
                op = self.operator_manager.select_operation()
                self._op_usage[op] = self._op_usage.get(op, 0) + 1
            except Exception:
                pass
            else:
                return op
        return self.adaptive_controller.get_operation()

    def _environmental_selection(self, parents, parent_fitness, parent_values,
                                 offspring, offspring_fitness,
                                 offspring_values):
        """(μ+λ) 存活选择：前沿优先、拥挤度次之，名额内按表达式去重。

        没有这一步时每代整体换血，实测种群的唯一表达式数会持续下降
        （pop=60：8 代后 19/60，20 代后 11/60）。去重的原因同
        ``NSGA2Search.environmental_selection``：同一表达式的多个副本在
        非支配排序里被当作独立个体，会把名额占满、挤掉其它不同表达式。
        """
        combined = list(parents) + list(offspring)
        combined_fitness = list(parent_fitness) + list(offspring_fitness)
        combined_values = list(parent_values) + list(offspring_values)
        fronts = self.nsga2.fast_non_dominated_sort(combined, combined_fitness)
        crowding = {}
        for front in fronts:
            crowding.update(
                self.nsga2.crowding_distance(front, combined_fitness))
        size = int(self.config.population_size)
        selected: list[int] = []
        seen = set()
        deferred: list[int] = []
        for front in fronts:
            for idx in sorted(front, key=lambda i: crowding.get(i, 0.0),
                              reverse=True):
                if len(selected) >= size:
                    break
                key = str(combined[idx])
                if key in seen:
                    deferred.append(idx)
                    continue
                seen.add(key)
                selected.append(idx)
            if len(selected) >= size:
                break
        for idx in deferred:
            if len(selected) >= size:
                break
            selected.append(idx)
        return ([combined[i] for i in selected],
                [combined_fitness[i] for i in selected],
                [combined_values[i] for i in selected])

    def _advance_population(self, parents, parent_fitness, parent_values,
                            fronts, crowding_dist, adaptive_info, factor_data):
        """生成子代；（可选）再做一次 (μ+λ) 存活选择。

        关闭存活选择时返回 ``(子代, None, None)``，调用方保持历史行为
        （整代替换、适应度留到下一代再算）。
        """
        offspring = self._generate_offspring(fronts, crowding_dist,
                                             adaptive_info)
        if not bool(getattr(self.config, "use_environmental_selection", False)):
            return offspring, None, None
        self.population = offspring
        offspring_fitness = self._evaluate_population(factor_data)
        return self._environmental_selection(
            parents, parent_fitness, parent_values, offspring,
            offspring_fitness, list(self._evaluated_factor_values))

    def _generate_offspring(self, fronts, crowding_dist, adaptive_info):
        del adaptive_info  # Kept for the existing private call signature.
        new_population = []
        elite_indices = list(fronts[0]) if fronts else []
        if self.config.dedup_in_search and len(elite_indices) > 1:
            elite_indices = self._dedup_elites(elite_indices)
        elite_count = int(self.config.population_size * self.config.elite_ratio)
        elite_count = min(elite_count, len(elite_indices))
        for i in range(elite_count):
            idx = elite_indices[i]
            if idx < len(self.population):
                new_population.append(self.operators.reproduce(self.population[idx]))
        while len(new_population) < self.config.population_size:
            op = self._select_operation()
            if op == 'mutation':
                parent = self.nsga2.tournament_selection(self.population, self.fitness_values, fronts, crowding_dist)
                child = self.operators.mutate(parent, self.adaptive_controller.mutation_rate)
                new_population.append(child)
            elif op == 'crossover':
                parent1 = self.nsga2.tournament_selection(self.population, self.fitness_values, fronts, crowding_dist)
                parent2 = self.nsga2.tournament_selection(self.population, self.fitness_values, fronts, crowding_dist)
                child1, child2 = self.operators.crossover(parent1, parent2, self.adaptive_controller.crossover_rate)
                new_population.append(child1)
                if len(new_population) < self.config.population_size:
                    new_population.append(child2)
            else:
                parent = self.nsga2.tournament_selection(self.population, self.fitness_values, fronts, crowding_dist)
                new_population.append(self.operators.reproduce(parent))
        return new_population[:self.config.population_size]
    def _should_stop(self):
        if self.config.target_fitness is not None:
            best_fitness = max(f[0] for f in self.fitness_values) if self.fitness_values else 0
            if best_fitness >= self.config.target_fitness:
                self.stop_reason = "target_fitness"
                return True

        budget = getattr(self.config, "time_budget_seconds", None)
        if (budget and self.start_time
                and (time.time() - self.start_time) > float(budget)):
            self.stop_reason = "time_budget"
            return True

        if self.adaptive_controller.stagnation_count >= self.config.stagnation_generations:
            self.stop_reason = "stagnation_controller"
            return True

        patience = int(getattr(self.config, "convergence_patience", 0) or 0)
        if patience and self._convergence_stagnation >= patience:
            self.stop_reason = "convergence_stagnation"
            return True

        window = int(getattr(self.config, "convergence_window", 0) or 0)
        if window and len(self._best_fitness_history) >= window:
            recent = np.asarray(self._best_fitness_history[-window:], dtype=float)
            if recent.size and float(np.std(recent)) < \
                    self.config.convergence_min_improvement:
                self.stop_reason = "convergence_variance"
                return True

        return bool(self._hypervolume_stop())

    def _hypervolume_stop(self) -> bool:
        """Hypervolume 收敛判据（opt-in）。

        默认 ``hv_convergence_patience=0``，此时直接返回 False，
        不会触发任何 HV 计算；HV 不适用（目标维度不支持等）时同样不拦截。
        """
        patience = int(getattr(self.config, "hv_convergence_patience", 0) or 0)
        if not patience:
            return False
        hv = self.compute_pareto_hypervolume()
        if hv is None:
            return False
        # 改善阈值取相对值：HV 的量级随目标数与问题尺度变化极大
        # （单点前沿的 HV 只有参考点余量的 k 次方），绝对阈值会直接失效。
        improved = (
            self._hv_best < 0.0
            or hv > self._hv_best * (1.0 + float(self.config.hv_min_improvement))
        )
        if improved:
            self._hv_best = hv
            self._hv_stagnation = 0
        else:
            self._hv_stagnation += 1
        if self._hv_stagnation >= patience:
            self.stop_reason = "hypervolume_convergence"
            return True
        return False

    def get_best_factors(self, top_k=10):
        sorted_best = sorted(self.best_individuals, key=lambda x: x[1][0], reverse=True)
        results = []
        for ind, fitness in sorted_best[:top_k]:
            results.append({'expression': str(ind), 'icir': fitness[0] if len(fitness) > 0 else 0, 'stability': fitness[1] if len(fitness) > 1 else 0, 'decay': fitness[2] if len(fitness) > 2 else 0, 'turnover': fitness[3] if len(fitness) > 3 else 1, 'fitness': fitness})
        return results
    def get_history(self): return self.history
    def get_state(self):
        return {'generation': self.generation, 'population_size': len(self.population), 'best_count': len(self.best_individuals), 'pareto_size': len(self.pareto_front), 'elapsed_time': time.time() - self.start_time, 'adaptive_state': self.adaptive_controller.get_state(), 'evaluator_stats': self.evaluator.get_stats()}

__all__ = ['GPv2Config', 'NSGA2', 'GeneticOperators', 'GPv2Search']
