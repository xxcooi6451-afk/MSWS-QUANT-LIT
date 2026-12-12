"""智能因子搜索 - 遗传编程 (GP) + 贝叶斯优化 (Optuna)。

提供：
- GeneticProgrammingSearch: 基于 DEAP 的遗传编程搜索
- BayesianOptimizationSearch: 基于 Optuna 的贝叶斯优化搜索
- SearchSpace: 搜索空间定义
- 统一搜索接口
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from quant.factors.dsl import get_default_registry, instantiate_template
from quant.factors.mining.ic_evaluator import ICReport, evaluate_factor

# ─── 搜索空间定义 ──────────────────────────────────────────────────────────────

@dataclass
class SearchDimension:
    """搜索维度定义。"""
    name: str
    dim_type: str  # "int", "float", "categorical", "bool"
    low: float | None = None      # int/float: 下界
    high: float | None = None     # int/float: 上界
    choices: list[Any] | None = None  # categorical: 选项列表
    log: bool = False                # float: 是否对数尺度
    step: float | None = None     # int: 步长


@dataclass
class SearchSpace:
    """搜索空间定义。

    包含：
    - 模板选择空间
    - 模板参数空间
    - 算子组合空间
    - 预处理参数空间
    """
    dimensions: list[SearchDimension] = field(default_factory=list)
    template_names: list[str] = field(default_factory=list)
    max_templates: int = 3
    min_templates: int = 1
    allow_repeated_templates: bool = False

    def add_dimension(self, dim: SearchDimension) -> SearchSpace:
        # 去重：如果同名维度已存在，更新它
        existing_idx = next((i for i, d in enumerate(self.dimensions) if d.name == dim.name), None)
        if existing_idx is not None:
            self.dimensions[existing_idx] = dim
        else:
            self.dimensions.append(dim)
        return self

    def add_int(self, name: str, low: int, high: int, step: int = 1, log: bool = False) -> SearchSpace:
        return self.add_dimension(SearchDimension(name, "int", float(low), float(high), log=log, step=float(step)))

    def add_float(self, name: str, low: float, high: float, log: bool = False) -> SearchSpace:
        return self.add_dimension(SearchDimension(name, "float", low, high, log=log))

    def add_categorical(self, name: str, choices: list[Any]) -> SearchSpace:
        return self.add_dimension(SearchDimension(name, "categorical", choices=choices))

    def add_bool(self, name: str) -> SearchSpace:
        return self.add_dimension(SearchDimension(name, "bool", choices=[True, False]))

    def get_param_names(self) -> list[str]:
        return [d.name for d in self.dimensions]

    def sample_random(self) -> dict[str, Any]:
        """随机采样参数。"""
        params = {}
        for dim in self.dimensions:
            if dim.dim_type == "int":
                low = int(dim.low) if dim.low is not None else 0
                high = int(dim.high) if dim.high is not None else 100
                step = int(dim.step) if dim.step is not None else 1
                if dim.step:
                    vals = list(range(low, high + 1, step))
                    params[dim.name] = np.random.choice(vals)
                else:
                    params[dim.name] = np.random.randint(low, high + 1)
            elif dim.dim_type == "float":
                if dim.log:
                    params[dim.name] = np.exp(np.random.uniform(np.log(dim.low), np.log(dim.high)))
                else:
                    params[dim.name] = np.random.uniform(dim.low, dim.high)
            elif dim.dim_type == "categorical":
                params[dim.name] = np.random.choice(dim.choices)
            elif dim.dim_type == "bool":
                params[dim.name] = np.random.choice([True, False])
        return params


# ─── 搜索结果 ──────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    """单次搜索迭代的结果。"""
    params: dict[str, Any]
    score: float
    ic_report: ICReport | None = None
    expression: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHistory:
    """搜索历史记录。"""
    results: list[SearchResult] = field(default_factory=list)
    best_score: float = -np.inf
    best_params: dict[str, Any] | None = None
    best_expression: str = ""

    def add(self, result: SearchResult) -> None:
        self.results.append(result)
        if result.score > self.best_score:
            self.best_score = result.score
            self.best_params = result.params
            self.best_expression = result.expression

    def get_top_k(self, k: int) -> list[SearchResult]:
        return sorted(self.results, key=lambda r: -r.score)[:k]


# ─── 基础搜索器接口 ────────────────────────────────────────────────────────────

class BaseFactorSearcher(ABC):
    """因子搜索器基类。"""

    def __init__(
        self,
        search_space: SearchSpace,
        panel: pd.DataFrame,
        forward_returns: pd.DataFrame,
        *,
        max_factors: int = 10,
        min_icir: float = 0.15,
        max_pair_corr: float = 0.7,
        random_state: int | None = None,
    ):
        self.search_space = search_space
        self.panel = panel
        self.forward_returns = forward_returns
        self.max_factors = max_factors
        self.min_icir = min_icir
        self.max_pair_corr = max_pair_corr
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)

        self.history = SearchHistory()
        self._panel_data = self._prepare_panel_data(panel)

    def _prepare_panel_data(self, panel: pd.DataFrame) -> dict[str, Any]:
        if isinstance(panel, dict):
            return panel or {}
        if panel.empty:
            return {}
        return cast(dict[str, Any], panel.to_dict("series"))

    def _build_factor_expression(self, params: dict[str, Any]) -> str:
        """根据参数构建因子表达式。"""
        get_default_registry()
        template_names = params.get("templates", ["momentum"])
        template_params = params.get("template_params", {})

        expressions: list[str] = []
        for _i, tname in enumerate(template_names):
            tpl_params = template_params.get(tname, {})
            # 合并搜索空间中的参数
            for dim in self.search_space.dimensions:
                if dim.name in params:
                    tpl_params[dim.name] = params[dim.name]
            expressions.append(instantiate_template(tname, tpl_params))

        if len(expressions) == 1:
            return expressions[0]
        return " * ".join(f"({e})" for e in expressions)

    def _evaluate_params(self, params: dict[str, Any]) -> SearchResult:
        """评估参数配置。"""
        expression = self._build_factor_expression(params)
        score, ic_report = self._evaluate_expression(expression)
        return SearchResult(
            params=params,
            score=score,
            ic_report=ic_report,
            expression=expression,
        )

    def _evaluate_expression(self, expression: str) -> tuple[float, ICReport | None]:
        """评估因子表达式，返回评分和IC报告。"""
        try:
            from quant.factors.mining.dsl import compile_factor
            compiled = compile_factor(expression, backend="pandas")

            close = self._panel_data.get("close")
            volume = self._panel_data.get("volume")

            if isinstance(close, pd.DataFrame):
                close_series = close.mean(axis=1)
            else:
                close_series = close

            if isinstance(volume, pd.DataFrame):
                volume_series = volume.mean(axis=1)
            else:
                volume_series = volume

            local_dict = {"close": close_series}
            if volume_series is not None:
                local_dict["volume"] = volume_series

            factor_values = compiled(local_dict)
            factor_series = pd.Series(factor_values, index=close_series.index)
            factor_series.name = "generated_factor"

            fwd_col = self.forward_returns.columns[0]
            fwd = self.forward_returns[fwd_col].reindex(self.forward_returns.index)

            ic_report = evaluate_factor(factor_series, fwd)

            score = abs(ic_report.icir) if ic_report.icir is not None else 0.0
            if ic_report.p_value is not None and ic_report.p_value < 0.05:
                score *= 1.2

        except Exception:
            return 0.0, None
        else:
            return score, ic_report

    @abstractmethod
    def search(self, n_iterations: int | None = None, **kwargs: Any) -> SearchHistory:
        """执行搜索。"""


# ─── 遗传编程搜索 (GP) ────────────────────────────────────────────────────────

class GeneticProgrammingSearch(BaseFactorSearcher):
    """遗传编程搜索器 - 基于 DEAP 框架。

    特性：
    - 表达式树进化
    - 交叉、变异、选择
    - 多目标优化 (ICIR, 稳定性, 衰减)
    - 精英保留
    """

    def __init__(
        self,
        search_space: SearchSpace,
        panel: pd.DataFrame,
        forward_returns: pd.DataFrame,
        *,
        max_factors: int = 10,
        min_icir: float = 0.15,
        max_pair_corr: float = 0.7,
        population_size: int = 50,
        generations: int = 20,
        cx_prob: float = 0.7,
        mut_prob: float = 0.2,
        elite_size: int = 2,
        tournament_size: int = 3,
        random_state: int | None = None,
    ):
        super().__init__(
            search_space, panel, forward_returns,
            max_factors=max_factors,
            min_icir=min_icir,
            max_pair_corr=max_pair_corr,
            random_state=random_state,
        )
        self.population_size = population_size
        self.generations = generations
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.elite_size = elite_size
        self.tournament_size = tournament_size

        self._init_deap()

    def _init_deap(self) -> None:
        """初始化 DEAP 框架。"""
        try:
            from deap import base, creator, gp, tools
            self.deap_available = True

            if not hasattr(creator, "FitnessMax"):
                creator.create("FitnessMax", base.Fitness, weights=(1.0,))
            if not hasattr(creator, "Individual"):
                creator.create("Individual", list, fitness=creator.FitnessMax)

            self.toolbox = base.Toolbox()

            self.pset = gp.PrimitiveSet("MAIN", 2)
            self.pset.renameArguments(ARG0="close", ARG1="volume")

            self.pset.addPrimitive(np.add, 2, name="add")
            self.pset.addPrimitive(np.subtract, 2, name="sub")
            self.pset.addPrimitive(np.multiply, 2, name="mul")
            self.pset.addPrimitive(self._protected_div, 2, name="div")
            self.pset.addPrimitive(np.abs, 1, name="abs")
            self.pset.addPrimitive(np.sqrt, 1, name="sqrt")
            self.pset.addPrimitive(np.log, 1, name="log")
            self.pset.addPrimitive(np.exp, 1, name="exp")

            self.pset.addPrimitive(self._rolling_mean, 2, name="rmean")
            self.pset.addPrimitive(self._rolling_std, 2, name="rstd")
            self.pset.addPrimitive(self._rolling_min, 2, name="rmin")
            self.pset.addPrimitive(self._rolling_max, 2, name="rmax")
            self.pset.addPrimitive(self._rolling_corr, 3, name="rcorr")

            self.pset.addPrimitive(self._pct_change, 2, name="pct")
            self.pset.addPrimitive(self._shift, 2, name="shift")

            self.pset.addEphemeralConstant("rand_const", lambda: np.random.uniform(-1, 1))
            self.pset.addEphemeralConstant("rand_int", lambda: np.random.randint(5, 60))

            self.toolbox.register("expr", gp.genHalfAndHalf, pset=self.pset, min_=2, max_=6)
            self.toolbox.register("individual", tools.initIterate, creator.Individual, self.toolbox.expr)
            self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
            self.toolbox.register("compile", gp.compile, pset=self.pset)

            self.toolbox.register("evaluate", self._eval_individual)
            self.toolbox.register("select", tools.selTournament, tournsize=self.tournament_size)
            self.toolbox.register("mate", gp.cxOnePoint)
            self.toolbox.register("expr_mut", gp.genFull, min_=1, max_=3)
            self.toolbox.register("mutate", gp.mutUniform, expr=self.toolbox.expr_mut, pset=self.pset)

        except ImportError:
            self.deap_available = False
            print("Warning: DEAP not available, GP search will use fallback mode")

    def _protected_div(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.divide(a, b, out=np.zeros_like(a), where=b!=0))

    def _rolling_mean(self, series: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
        return cast(npt.NDArray[np.float64], pd.Series(series).rolling(window=int(window), min_periods=int(window)).mean().values)

    def _rolling_std(self, series: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
        return cast(npt.NDArray[np.float64], pd.Series(series).rolling(window=int(window), min_periods=int(window)).std().values)

    def _rolling_min(self, series: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
        return cast(npt.NDArray[np.float64], pd.Series(series).rolling(window=int(window), min_periods=int(window)).min().values)

    def _rolling_max(self, series: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
        return cast(npt.NDArray[np.float64], pd.Series(series).rolling(window=int(window), min_periods=int(window)).max().values)

    def _rolling_corr(self, series1: npt.NDArray[np.float64], series2: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
        s1 = pd.Series(series1)
        s2 = pd.Series(series2)
        return cast(npt.NDArray[np.float64], s1.rolling(window=int(window), min_periods=int(window)).corr(s2).values)

    def _pct_change(self, series: npt.NDArray[np.float64], periods: int) -> npt.NDArray[np.float64]:
        return cast(npt.NDArray[np.float64], pd.Series(series).pct_change(periods=int(periods)).values)

    def _shift(self, series: npt.NDArray[np.float64], periods: int) -> npt.NDArray[np.float64]:
        return cast(npt.NDArray[np.float64], pd.Series(series).shift(periods=int(periods)).values)

    def _eval_individual(self, individual: Any) -> tuple[float]:
        if not self.deap_available:
            return (0.0,)

        try:
            func = self.toolbox.compile(expr=individual)
            close = self._panel_data.get("close")
            volume = self._panel_data.get("volume")

            if close is None:
                return (0.0,)
            if isinstance(close, pd.DataFrame):
                close_vals = close.mean(axis=1).values
            else:
                close_vals = close.values if hasattr(close, "values") else close

            if volume is None:
                volume_vals = np.zeros_like(close_vals)
            elif isinstance(volume, pd.DataFrame):
                volume_vals = volume.mean(axis=1).values
            else:
                volume_vals = volume.values if hasattr(volume, "values") else volume

            factor_vals = func(close_vals, volume_vals)
            factor_series = pd.Series(factor_vals, index=self.forward_returns.index)

            fwd_col = self.forward_returns.columns[0]
            fwd = self.forward_returns[fwd_col].reindex(self.forward_returns.index)

            ic_report = evaluate_factor(factor_series, fwd)

            score = abs(ic_report.icir) if ic_report.icir is not None else 0.0
            if ic_report.p_value is not None and ic_report.p_value < 0.05:
                score *= 1.2

        except Exception:
            return (0.0,)
        else:
            return (score,)

    def search(self, n_iterations: int | None = None, **kwargs: Any) -> SearchHistory:
        del kwargs  # 配置已在初始化时固定，保留旧签名。
        if not self.deap_available:
            print("DEAP not available, falling back to random search")
            return self._fallback_random_search(n_iterations or self.generations)

        from deap import tools
        n_gen = n_iterations or self.generations
        pop = self.toolbox.population(n=self.population_size)

        halloffame = tools.HallOfFame(self.elite_size)

        stats = tools.Statistics(lambda ind: ind.fitness.values[0])
        stats.register("avg", np.mean)
        stats.register("std", np.std)
        stats.register("min", np.min)
        stats.register("max", np.max)

        for gen in range(n_gen):
            offspring = self.toolbox.select(pop, len(pop) - self.elite_size)
            offspring = list(map(self.toolbox.clone, offspring))

            for child1, child2 in zip(offspring[::2], offspring[1::2], strict=False):
                if np.random.random() < self.cx_prob:
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            for mutant in offspring:
                if np.random.random() < self.mut_prob:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values

            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses, strict=False):
                ind.fitness.values = fit

            pop[:self.elite_size] = halloffame.items
            halloffame.update(pop)
            pop[self.elite_size:] = offspring

            best_ind = halloffame[0]
            best_score = best_ind.fitness.values[0]
            best_expr = str(best_ind)

            result = SearchResult(
                params={"generation": gen},
                score=best_score,
                expression=best_expr,
                metadata={"generation": gen, "population_size": len(pop)}
            )
            self.history.add(result)

            if gen % 5 == 0:
                print(f"GP Gen {gen}: best_score={best_score:.4f}")

        return self.history

    def _fallback_random_search(self, n_iterations: int) -> SearchHistory:
        for _i in range(n_iterations):
            params = self.search_space.sample_random()
            result = self._evaluate_params(params)
            self.history.add(result)
        return self.history


# ─── 贝叶斯优化搜索 ──────────────────────────────────────────────────────────

class BayesianOptimizationSearch(BaseFactorSearcher):
    """贝叶斯优化搜索器 - 基于 Optuna 框架。"""

    def __init__(
        self,
        search_space: SearchSpace,
        panel: pd.DataFrame,
        forward_returns: pd.DataFrame,
        *,
        max_factors: int = 10,
        min_icir: float = 0.15,
        max_pair_corr: float = 0.7,
        n_trials: int = 100,
        sampler: str = "tpe",
        pruner: str = "median",
        direction: str = "maximize",
        random_state: int | None = None,
    ):
        super().__init__(
            search_space, panel, forward_returns,
            max_factors=max_factors,
            min_icir=min_icir,
            max_pair_corr=max_pair_corr,
            random_state=random_state,
        )
        self.n_trials = n_trials
        self.sampler_name = sampler
        self.pruner_name = pruner
        self.direction = direction
        self.study = None
        self._init_optuna()

    def _init_optuna(self) -> None:
        try:
            import optuna
            self.optuna_available = True

            if self.sampler_name == "tpe":
                sampler = optuna.samplers.TPESampler(seed=self.random_state)
            elif self.sampler_name == "cmaes":
                sampler = optuna.samplers.CmaEsSampler(seed=self.random_state)
            else:
                sampler = optuna.samplers.RandomSampler(seed=self.random_state)

            if self.pruner_name == "median":
                pruner = optuna.pruners.MedianPruner(n_warmup_steps=5)
            elif self.pruner_name == "percentile":
                pruner = optuna.pruners.PercentilePruner(25, n_warmup_steps=5)
            else:
                pruner = optuna.pruners.NopPruner()

            self.study = optuna.create_study(
                direction=self.direction,
                sampler=sampler,
                pruner=pruner,
                study_name=f"factor_search_{hashlib.md5(str(self.search_space).encode()).hexdigest()[:8]}",
            )

        except ImportError:
            self.optuna_available = False
            print("Warning: Optuna not available, Bayesian optimization will use fallback mode")

    def _objective(self, trial) -> float:
        params = {}
        for dim in self.search_space.dimensions:
            if dim.dim_type == "int":
                params[dim.name] = trial.suggest_int(dim.name, int(dim.low), int(dim.high), step=int(dim.step) if dim.step else 1, log=dim.log)
            elif dim.dim_type == "float":
                params[dim.name] = trial.suggest_float(dim.name, dim.low, dim.high, log=dim.log)
            elif dim.dim_type == "categorical":
                params[dim.name] = trial.suggest_categorical(dim.name, dim.choices)
            elif dim.dim_type == "bool":
                params[dim.name] = trial.suggest_categorical(dim.name, [True, False])

        result = self._evaluate_params(params)
        return result.score

    def search(self, n_iterations: int = None, **kwargs) -> SearchHistory:
        del kwargs  # 配置已在初始化时固定，保留旧签名。
        if not self.optuna_available:
            print("Optuna not available, falling back to random search")
            return self._fallback_random_search(n_iterations or self.n_trials)

        import optuna
        n_trials = n_iterations or self.n_trials
        self.study.optimize(self._objective, n_trials=n_trials, show_progress_bar=True)

        for trial in self.study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                params = trial.params
                result = self._evaluate_params(params)
                result.metadata["trial_number"] = trial.number
                self.history.add(result)

        print(f"Best score: {self.study.best_value:.4f}")
        print(f"Best params: {self.study.best_params}")

        return self.history

    def _fallback_random_search(self, n_iterations: int) -> SearchHistory:
        for _i in range(n_iterations):
            params = self.search_space.sample_random()
            result = self._evaluate_params(params)
            self.history.add(result)
        return self.history

    def get_param_importance(self) -> dict[str, float]:
        if not self.optuna_available or self.study is None:
            return {}
        try:
            import optuna
            return optuna.importance.get_param_importances(self.study)
        except Exception:
            return {}

    def plot_optimization_history(self) -> Any:
        if not self.optuna_available or self.study is None:
            return None
        try:
            import optuna.visualization as vis
            return vis.plot_optimization_history(self.study)
        except Exception:
            return None


# ─── 统一搜索接口 ────────────────────────────────────────────────────────────

def create_search_space_from_templates(
    template_names: list[str],
    param_ranges: dict[str, tuple] | None = None,
) -> SearchSpace:
    registry = get_default_registry()
    space = SearchSpace(template_names=template_names)

    for tname in template_names:
        template = registry.get(tname)
        if not template:
            continue
        for param in template.parameters:
            if param.constraints:
                if "min" in param.constraints and "max" in param.constraints:
                    if param.param_type == "int":
                        space.add_int(param.name, param.constraints["min"], param.constraints["max"])
                    elif param.param_type == "float":
                        space.add_float(param.name, param.constraints["min"], param.constraints["max"])
            elif param.param_type == "int":
                space.add_int(param.name, 1, 252)
            elif param.param_type == "float":
                space.add_float(param.name, 0.01, 10.0)
            elif param.param_type == "categorical":
                space.add_categorical(param.name, param.constraints.get("choices", []))

    if param_ranges:
        for name, (low, high, *rest) in param_ranges.items():
            step = rest[0] if rest else None
            log = rest[1] if len(rest) > 1 else False
            existing = next((d for d in space.dimensions if d.name == name), None)
            if existing:
                existing.low = low
                existing.high = high
                existing.step = step
                existing.log = log
            else:
                space.add_int(name, low, high, step=step, log=log)

    return space


def run_gp_search(
    panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    search_space: SearchSpace | None = None,
    template_names: list[str] | None = None,
    **kwargs,
) -> SearchHistory:
    if search_space is None:
        if template_names is None:
            template_names = ["momentum", "mean_reversion", "volatility", "reversal"]
        search_space = create_search_space_from_templates(template_names)

    searcher = GeneticProgrammingSearch(search_space, panel, forward_returns, **kwargs)
    return searcher.search(kwargs.get("n_iterations"))


def run_bayesian_search(
    panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    search_space: SearchSpace | None = None,
    template_names: list[str] | None = None,
    **kwargs,
) -> SearchHistory:
    if search_space is None:
        if template_names is None:
            template_names = ["momentum", "mean_reversion", "volatility", "reversal"]
        search_space = create_search_space_from_templates(template_names)

    searcher = BayesianOptimizationSearch(search_space, panel, forward_returns, **kwargs)
    return searcher.search(kwargs.get("n_iterations"))


def create_default_search_space() -> SearchSpace:
    space = SearchSpace()
    space.add_int("n", 5, 120, step=5)
    space.add_int("fast", 5, 30, step=1)
    space.add_int("slow", 20, 60, step=5)
    space.add_int("signal", 5, 20, step=1)
    space.add_float("threshold", 0.01, 0.5, log=True)
    space.add_categorical("preprocessing", ["none", "winsorize", "standardize", "winsorize+standardize"])
    return space


__all__ = [
    "SearchDimension",
    "SearchSpace",
    "SearchResult",
    "SearchHistory",
    "BaseFactorSearcher",
    "GeneticProgrammingSearch",
    "BayesianOptimizationSearch",
    "create_search_space_from_templates",
    "run_gp_search",
    "run_bayesian_search",
    "create_default_search_space",
]
