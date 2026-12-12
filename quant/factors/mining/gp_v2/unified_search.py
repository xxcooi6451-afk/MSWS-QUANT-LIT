"""GP v2.0 统一搜索接口

实现 BaseFactorSearcher 接口，与现有 GeneticProgrammingSearch/BayesianOptimizationSearch 保持一致
"""

import random
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from .adapter import PanelData, adapt_panel_data
from .search.gp_v2_search import GPv2Config, GPv2Search

# 导入现有接口类型（用于类型提示和兼容）
try:
    from quant.factors.mining.smart_search import (
        BaseFactorSearcher,
        SearchDimension,
        SearchHistory,
        SearchResult,
        SearchSpace,
    )
    SMART_SEARCH_AVAILABLE = True
except ImportError:
    SMART_SEARCH_AVAILABLE = False
    # 定义最小兼容类型
    from typing import Protocol
    class _SearchSpace(Protocol):
        pass
    class _SearchDimension(Protocol):
        pass
    class _SearchResult(Protocol):
        pass
    class _SearchHistory(Protocol):
        pass
    class _BaseFactorSearcher(Protocol):
        pass
    SearchSpace = _SearchSpace
    SearchDimension = _SearchDimension
    SearchResult = _SearchResult
    SearchHistory = _SearchHistory
    BaseFactorSearcher = _BaseFactorSearcher


# The legacy GP implementation uses module-level ``random`` / ``np.random``.
# Serialize seeded runs so concurrent HTTP tasks cannot reseed each other.
_GP_RANDOM_LOCK = threading.RLock()


@dataclass
class GPv2SearchResult:
    """GP v2.0 搜索结果"""
    expression: str
    score: float
    icir: float
    stability: float
    decay: float
    turnover: float
    fitness: list[float]
    metadata: dict[str, Any]
    generation: int


@dataclass
class GPv2SearchHistory:
    """GP v2.0 搜索历史"""
    results: list[GPv2SearchResult] = field(default_factory=list)
    pareto_front: list[GPv2SearchResult] = field(default_factory=list)
    best_score: float = -np.inf
    best_expression: str = ""
    best_fitness: list[float] = field(default_factory=list)
    generation_stats: list[dict[str, Any]] = field(default_factory=list)

    def add(self, result: GPv2SearchResult) -> None:
        self.results.append(result)
        if result.score > self.best_score:
            self.best_score = result.score
            self.best_expression = result.expression
            self.best_fitness = result.fitness

    def get_top_k(self, k: int) -> list[GPv2SearchResult]:
        return sorted(self.results, key=lambda r: -r.score)[:k]

    def get_pareto_front(self, limit: int | None = None) -> list[GPv2SearchResult]:
        """Return the most recent non-dominated front (ICIR-sorted)."""
        front = sorted(self.pareto_front, key=lambda r: -r.icir)
        return front[:limit] if limit is not None else front

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "expression": r.expression,
            "score": r.score,
            "icir": r.icir,
            "stability": r.stability,
            "decay": r.decay,
            "turnover": r.turnover,
            "generation": r.generation,
        } for r in self.results])


def _merge_seed_expressions(config: GPv2Config,
                            extra: list[str] | None) -> None:
    """Append ``extra`` expressions that the config does not already carry."""
    if not extra:
        return
    merged = list(config.seed_expressions or [])
    for expr in extra:
        if expr not in merged:
            merged.append(expr)
    config.seed_expressions = merged


class GPv2UnifiedSearch:
    """GP v2.0 统一搜索器

    兼容现有 smart_search.BaseFactorSearcher 接口
    支持：
    - 现有的 SearchSpace 配置
    - panel + forward_returns 数据格式
    - 相同的搜索参数 (max_factors, min_icir, max_pair_corr)
    """
    """GP v2.0 统一搜索器

    兼容现有 smart_search.BaseFactorSearcher 接口
    支持：
    - 现有的 SearchSpace 配置
    - panel + forward_returns 数据格式
    - 相同的搜索参数 (max_factors, min_icir, max_pair_corr)
    """

    def __init__(
        self,
        search_space: SearchSpace | None = None,
        panel: dict[str, Any] | pd.DataFrame = None,
        forward_returns: pd.DataFrame = None,
        *,
        max_factors: int = 10,
        min_icir: float = 0.15,
        max_pair_corr: float = 0.7,
        random_state: int | None = None,
        # GP v2.0 特有参数
        population_size: int = 200,
        max_generations: int = 100,
        max_depth: int = 6,
        elite_ratio: float = 0.1,
        stagnation_generations: int = 20,
        n_jobs: int = -1,
        use_adaptive: bool = True,
        use_heuristic_seeding: bool = True,
        checkpoint_path: str | None = None,
        checkpoint_every: int = 5,
        resume_from_checkpoint: bool = True,
        use_templates: bool = False,
        template_names: list[str] | None = None,
        dedup_in_search: bool = False,
        dedup_threshold: float = 0.9,
        seed_expressions: list[str] | None = None,
        use_adaptive_operator_selection: bool = False,
        operator_selection_strategy: str = "sab",
        time_budget_seconds: float | None = None,
        convergence_patience: int = 0,
        convergence_min_improvement: float = 1e-4,
        convergence_window: int = 0,
        use_panel_ic: bool | None = None,
        gp_config: GPv2Config | None = None,
    ):
        # 兼容基类参数
        self.search_space = search_space
        self.max_factors = max_factors
        self.min_icir = min_icir
        self.max_pair_corr = max_pair_corr
        self.random_state = random_state

        # 存储原始数据
        self._raw_panel = panel
        self._raw_returns = forward_returns
        self._panel_data: PanelData | None = None

        # GP v2.0 配置
        if gp_config is not None:
            self.gp_config = gp_config
        else:
            self.gp_config = GPv2Config(
                population_size=population_size,
                max_generations=max_generations,
                max_depth=max_depth,
                min_depth=2,
                elite_ratio=elite_ratio,
                stagnation_generations=stagnation_generations,
                n_jobs=n_jobs,
                checkpoint_path=checkpoint_path,
                checkpoint_every=checkpoint_every,
                resume_from_checkpoint=resume_from_checkpoint,
                use_templates=use_templates,
                template_names=template_names,
                dedup_in_search=dedup_in_search,
                dedup_threshold=dedup_threshold,
                use_adaptive_operator_selection=use_adaptive_operator_selection,
                operator_selection_strategy=operator_selection_strategy,
                time_budget_seconds=time_budget_seconds,
                convergence_patience=convergence_patience,
                convergence_min_improvement=convergence_min_improvement,
                convergence_window=convergence_window,
                use_panel_ic=bool(use_panel_ic),
                seed_expressions=list(seed_expressions) if seed_expressions else None,
            )
        if gp_config is not None and use_panel_ic is not None:
            self.gp_config.use_panel_ic = bool(use_panel_ic)

        _merge_seed_expressions(self.gp_config, seed_expressions)

        self.use_adaptive = use_adaptive
        self.use_heuristic_seeding = use_heuristic_seeding

        # 搜索器实例 (延迟初始化)
        self._searcher: GPv2Search | None = None
        self._history = GPv2SearchHistory()
        #: Optional ``callable(generation, max_generations)`` progress reporter,
        #: forwarded to the underlying :class:`GPv2Search`.
        self.progress_callback: Callable[[int, int], None] | None = None

    def _prepare_data(self) -> PanelData:
        """准备并缓存适配后的数据"""
        if self._panel_data is None:
            if self._raw_panel is None or self._raw_returns is None:
                raise ValueError("panel 和 forward_returns 必须在初始化时提供")
            self._panel_data = adapt_panel_data(self._raw_panel, self._raw_returns)
        return self._panel_data

    def _build_searcher(self) -> GPv2Search:
        """构建 GP v2.0 搜索器"""
        if self._searcher is None:
            panel_data = self._prepare_data()
            self._searcher = GPv2Search(self.gp_config)
            # 把原始面板转交进去：否则 _get_factor_data 拿不到真实 volume，
            # 会退化成 volume=close、turnover≈1 的合成特征（见 set_raw_panel）。
            self._searcher.set_raw_panel(self._raw_panel)
            # 预热：设置评估数据
            self._searcher.evaluator.set_data(panel_data.factor_panel, panel_data.returns_panel)
        return self._searcher

    def search(self, n_iterations: int | None = None, **kwargs: Any) -> GPv2SearchHistory:
        """Run with an isolated, reproducible process-global RNG scope."""
        with _GP_RANDOM_LOCK:
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            try:
                if self.random_state is not None:
                    random.seed(self.random_state)
                    np.random.seed(self.random_state)
                return self._search(n_iterations=n_iterations, **kwargs)
            finally:
                if self.random_state is not None:
                    random.setstate(python_state)
                    np.random.set_state(numpy_state)

    def _search(self, n_iterations: int | None = None, **kwargs: Any) -> GPv2SearchHistory:
        """执行搜索

        Args:
            n_iterations: 最大代数 (覆盖 max_generations)
            **kwargs: 传递给 fit()

        Returns:
            GPv2SearchHistory: 搜索历史
        """
        searcher = self._build_searcher()
        # 延迟构建意味着回调可能在 searcher 建好之后才设置，这里补一次。
        searcher.progress_callback = self.progress_callback

        # 覆盖最大代数
        if n_iterations is not None:
            searcher.config.max_generations = n_iterations

        panel_data = self._prepare_data()

        # 运行搜索
        best_individuals = searcher.fit(panel_data.factor_panel, panel_data.returns_panel)

        # 转换结果格式
        self._history = GPv2SearchHistory()
        for ind, fitness in best_individuals:
            result = GPv2SearchResult(
                expression=str(ind),
                score=fitness[0] if len(fitness) > 0 else 0.0,  # ICIR 作为主分数
                icir=fitness[0] if len(fitness) > 0 else 0.0,
                stability=fitness[1] if len(fitness) > 1 else 0.0,
                decay=fitness[2] if len(fitness) > 2 else 0.0,
                turnover=fitness[3] if len(fitness) > 3 else 1.0,
                fitness=fitness,
                metadata={
                    "generation": searcher.generation,
                    "tree_size": ind.get_size(),
                    "tree_depth": ind.get_depth(),
                },
                generation=searcher.generation,
            )
            self._history.add(result)

        # 暴露最后一代的非支配前沿（多目标验收口径）
        for item in searcher.get_pareto_front():
            fitness = list(item.get("fitness", []))
            self._history.pareto_front.append(
                GPv2SearchResult(
                    expression=str(item.get("expression", "")),
                    score=float(item.get("icir", fitness[0] if fitness else 0.0)),
                    icir=float(item.get("icir", 0.0)),
                    stability=float(item.get("stability", 0.0)),
                    decay=float(item.get("decay", 0.0)),
                    turnover=float(item.get("turnover", 1.0)),
                    fitness=fitness,
                    metadata={"generation": item.get("generation", searcher.generation)},
                    generation=int(item.get("generation", searcher.generation)),
                )
            )

        # 添加代际统计
        self._history.generation_stats = searcher.history

        return self._history

    def get_best_factors(self, top_k: int = 10) -> list[dict[str, Any]]:
        """获取最优因子 (兼容现有接口)"""
        return self._history.get_top_k(top_k)

    def get_history_df(self) -> pd.DataFrame:
        """获取历史数据框"""
        return self._history.to_dataframe()

    def get_state(self) -> dict[str, Any]:
        """获取搜索器状态"""
        if self._searcher:
            return self._searcher.get_state()
        return {}

    def get_trial_ledger(self) -> dict[str, Any]:
        """Return all unique trials and actual evaluations from this run."""
        if self._searcher is None:
            return {
                "trial_family": "gp_v2_search",
                "n_trials": 0,
                "n_evaluations": 0,
                "trials": [],
            }
        return self._searcher.trial_ledger.to_dict()


def run_gp_v2_search(
    panel: dict[str, Any] | pd.DataFrame,
    forward_returns: pd.DataFrame,
    search_space: SearchSpace | None = None,
    template_names: list[str] | None = None,
    **kwargs,
) -> GPv2SearchHistory:
    """统一搜索入口函数 (兼容 run_gp_search 接口)

    Args:
        panel: 面板数据 dict 或 DataFrame
        forward_returns: 前向收益率 DataFrame
        search_space: 搜索空间 (可选，兼容现有接口)
        template_names: 模板名称列表 (可选，兼容现有接口)
        **kwargs: 传递给 GPv2UnifiedSearch

    Returns:
        GPv2SearchHistory: 搜索历史

    Example:
        >>> history = run_gp_v2_search(panel, forward_returns, population_size=100, max_generations=50)
        >>> best = history.get_best_factors(5)
    """
    # 忽略 search_space 和 template_names (GP v2.0 使用启发式种子)
    # 但保留参数以保持接口兼容

    n_iterations = kwargs.pop("n_iterations", None)
    searcher = GPv2UnifiedSearch(
        search_space=search_space,
        panel=panel,
        forward_returns=forward_returns,
        **kwargs,
    )

    return searcher.search(n_iterations)


# 兼容别名
run_gp_search_v2 = run_gp_v2_search


__all__ = [
    "GPv2UnifiedSearch",
    "GPv2SearchResult",
    "GPv2SearchHistory",
    "run_gp_v2_search",
    "run_gp_search_v2",
]
