# Unified Expression Evaluator with Vectorized Metrics
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from quant.factors.mining.gp_v2.evaluation.vectorized_eval import (
    VectorizedConfig,
    VectorizedEvaluator,
)

from .expression_evaluator import ExpressionEvaluator
from .expression_tree import (
    detect_lookahead,
    parse_expression,
    validate_expression,
)

if TYPE_CHECKING:
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd


@dataclass
class FactorMetrics:
    """Computed metrics for a factor expression."""
    factor_expr: str
    icir: float = 0.0
    stability: float = 0.0
    decay: float = 0.0
    turnover: float = 1.0
    fitness: float = 0.0
    error: str | None = None
    # Correction fields for multiple testing
    correction_rejected: bool = False
    correction_threshold: float = 0.0
    correction_p_value: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            'factor_expr': self.factor_expr,
            'icir': self.icir,
            'stability': self.stability,
            'decay': self.decay,
            'turnover': self.turnover,
            'fitness': self.fitness,
            'error': self.error,
            'correction_rejected': self.correction_rejected,
            'correction_threshold': self.correction_threshold,
            'correction_p_value': self.correction_p_value,
        }

class UnifiedEvaluator:
    """
    Unified evaluator that combines:
    1. Expression parsing (parse_expression)
    2. Expression evaluation on panel data (ExpressionEvaluator)
    3. Vectorized metric computation (VectorizedEvaluator)
    """

    def __init__(
        self,
        panel: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None = None,
        config: VectorizedConfig | None = None,
        panel_cache_dir: str | None = None,
    ):
        """
        Args:
            panel: Dict of feature DataFrames (close, volume, open, high, low, etc.)
            returns_panel: Forward returns DataFrame (if None, computed from close)
            config: VectorizedConfig for metric computation
            panel_cache_dir: opt-in directory for a persistent expression->panel
                cache keyed on a fingerprint of ``panel`` (plan 1.3). ``None``
                disables it so the cold evaluation path is unchanged.
        """
        self.panel: dict[str, pd.DataFrame] = panel
        self.config = config or VectorizedConfig()

        # Compute returns if not provided
        if returns_panel is not None:
            self.returns_panel = returns_panel
        else:
            if 'close' not in panel:
                raise ValueError("Panel must contain 'close' to compute returns")
            close = panel['close']
            self.returns_panel = close.pct_change(1).shift(-1)

        # Initialize evaluators. The compiled evaluator adds subexpression
        # caching and fast rolling corr/cov kernels on top of the baseline
        # expression evaluator (identical semantics).
        try:
            from quant.factors.compiler import CompiledEvaluator

            self.expr_evaluator = CompiledEvaluator(panel)
        except Exception:
            self.expr_evaluator = ExpressionEvaluator(panel)
        self.vec_evaluator = VectorizedEvaluator(self.config)

        # Bounded LRU for expression panels. The previous plain dict ignored
        # both use_cache=False and cache_size, making memory use unbounded.
        self._factor_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._canonical_cache_keys: dict[str, str] = {}
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        # The forward-return panel is immutable for the lifetime of an
        # evaluator. Cache its full-panel rank once and share it across factors.
        self._returns_rank: pd.DataFrame | None = None
        self._panel_cache: Any = self._build_panel_cache(panel_cache_dir)

        # Process pool for parallel evaluation (lazily created)
        self._process_pool: ProcessPoolExecutor | None = None
        self._process_pool_jobs: int | None = None

        # Commonly used factor expressions for warmup
        self._WARMUP_EXPRESSIONS = [
            'ts_mean(close, 5)', 'ts_mean(close, 10)', 'ts_mean(close, 20)', 'ts_mean(close, 30)', 'ts_mean(close, 60)',
            'ts_std(close, 5)', 'ts_std(close, 10)', 'ts_std(close, 20)', 'ts_std(close, 30)', 'ts_std(close, 60)',
            'ts_rank(close, 5)', 'ts_rank(close, 10)', 'ts_rank(close, 20)', 'ts_rank(close, 30)', 'ts_rank(close, 60)',
            'ts_zscore(close, 5)', 'ts_zscore(close, 10)', 'ts_zscore(close, 20)', 'ts_zscore(close, 30)', 'ts_zscore(close, 60)',
            'ts_corr(close, volume, 5)', 'ts_corr(close, volume, 10)', 'ts_corr(close, volume, 20)', 'ts_corr(close, volume, 30)', 'ts_corr(close, volume, 60)',
            'ts_delta(close, 1)', 'ts_delta(close, 5)', 'ts_delta(close, 10)', 'ts_delta(close, 20)',
            'ts_returns(close, 1)', 'ts_returns(close, 5)', 'ts_returns(close, 10)',
            'ts_sum(volume, 5)', 'ts_sum(volume, 10)', 'ts_sum(volume, 20)', 'ts_sum(volume, 60)',
            'ts_min(close, 10)', 'ts_min(close, 20)', 'ts_max(close, 10)', 'ts_max(close, 20)',
            'ts_mean(close, 10) / ts_std(close, 10)', 'ts_mean(close, 20) / ts_std(close, 20)',
            'ts_rank(close, 10) + ts_rank(volume, 10)', 'ts_rank(close, 20) + ts_rank(volume, 20)',
            'ts_zscore(close, 10) * ts_rank(close, 10)', 'ts_corr(close, volume, 20) - ts_rank(close, 10)',
            'ts_mean(volume, 20)', 'ts_std(volume, 20)',
            'ts_returns(close, 20)', 'ts_delta(volume, 5)',
        ]

    def _build_panel_cache(self, panel_cache_dir: str | None) -> Any | None:
        """Create the opt-in persistent panel cache (``None`` when disabled)."""
        if panel_cache_dir is None or not getattr(self.config, "use_cache", True):
            return None
        try:
            from .panel_cache import FactorPanelCache, panel_fingerprint

            return FactorPanelCache(
                panel_cache_dir, panel_fingerprint(self.panel)
            )
        except Exception as exc:  # never let caching break evaluation
            import logging

            logging.getLogger(__name__).warning("面板缓存初始化失败: %s", exc)
            return None

    def panel_cache_stats(self) -> dict[str, Any] | None:
        """Cache counters (``None`` when the panel cache is disabled)."""
        return None if self._panel_cache is None else self._panel_cache.stats()

    def cache_stats(self) -> dict[str, Any]:
        """Return memory-LRU counters using a workload-independent schema."""
        total = self._cache_hits + self._cache_misses
        return {
            "enabled": bool(getattr(self.config, "use_cache", True)),
            "entries": len(self._factor_cache),
            "max_entries": max(0, int(getattr(self.config, "cache_size", 0))),
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "hit_rate": self._cache_hits / total if total else 0.0,
        }

    def _cache_factor(self, expression: str, factor_df: pd.DataFrame) -> None:
        if not getattr(self.config, "use_cache", True):
            return
        max_entries = max(0, int(getattr(self.config, "cache_size", 0)))
        if max_entries == 0:
            return
        self._factor_cache.pop(expression, None)
        while len(self._factor_cache) >= max_entries:
            self._factor_cache.popitem(last=False)
        self._factor_cache[expression] = factor_df

    def evaluate_expression(self, expression: str) -> pd.DataFrame:
        """
        Parse and evaluate an expression string on the panel data.

        Args:
            expression: Expression string like 'ts_mean(close, 20)'

        Returns:
            DataFrame with factor values (dates x assets)
        """
        from quant.factors.mining.canonical import normalize_expression

        normalized = normalize_expression(expression, allowed_features=self.panel)
        cache_key = self._canonical_cache_keys.setdefault(
            normalized.ast_hash, expression,
        )

        # Check the in-memory LRU using the first spelling for compatibility.
        cache_enabled = bool(getattr(self.config, "use_cache", True))
        if cache_enabled and cache_key in self._factor_cache:
            factor_df = self._factor_cache.pop(cache_key)
            self._factor_cache[cache_key] = factor_df
            self._cache_hits += 1
            return factor_df
        if cache_enabled:
            self._cache_misses += 1

        # Persistent panel cache: a fresh process can skip re-evaluation.
        if self._panel_cache is not None:
            cached = self._panel_cache.get(normalized.canonical)
            if cached is not None:
                self._cache_factor(cache_key, cached)
                return cached

        # Evaluate the original tree; canonicalization supplies identity only.
        node = parse_expression(expression)
        factor_df = self.expr_evaluator.evaluate(node)

        self._cache_factor(cache_key, factor_df)
        if self._panel_cache is not None:
            self._panel_cache.set(normalized.canonical, factor_df)
        return factor_df

    def compute_metrics(self, expression: str) -> FactorMetrics:
        """
        Compute all metrics for an expression.

        Args:
            expression: Expression string

        Returns:
            FactorMetrics with icir, stability, decay, turnover
        """
        try:
            # Get factor values and compute metrics on the fast vectorized path.
            factor_df = self.evaluate_expression(expression)
            return self._evaluate_single_metric(expression, factor_df)
        except Exception as e:
            return FactorMetrics(
                factor_expr=expression,
                error=str(e)
            )

    def evaluate_batch(
        self,
        expressions: list[str],
        n_jobs: int = -1,
        apply_correction: bool = False,
        correction_method: str = "fdr_bh",
        alpha: float = 0.05,
    ) -> dict[str, FactorMetrics]:
        """Evaluate multiple expressions, optionally applying correction."""
        if not expressions:
            return {}

        results = self._run_batch(expressions, n_jobs)

        if apply_correction and correction_method != "none":
            self._apply_statistical_correction(results, correction_method, alpha)

        for expr in expressions:
            if expr not in results:
                results[expr] = FactorMetrics(factor_expr=expr, error="Factor evaluation failed")

        return results

    def _run_batch(self, expressions: list[str], n_jobs: int) -> dict[str, FactorMetrics]:
        """Dispatch a batch to the process pool when worthwhile, else serial."""
        if n_jobs and n_jobs != 1 and len(expressions) >= _MIN_PROCESS_BATCH:
            try:
                return self._evaluate_batch_processes(expressions, n_jobs)
            except Exception as exc:
                self._warn_pool_unavailable(exc)
                self._process_pool = None
        return self._evaluate_batch_inprocess(expressions)

    @staticmethod
    def _warn_pool_unavailable(exc: Exception) -> None:
        """Warn once per process that the worker pool could not be created."""
        global _PROCESS_WARNED
        if _PROCESS_WARNED:
            return
        import warnings

        warnings.warn(
            "process-pool parallelism unavailable, falling back to serial "
            f"evaluation: {exc}",
            RuntimeWarning,
            stacklevel=3,
        )
        _PROCESS_WARNED = True

    def _evaluate_batch_inprocess(self, expressions: list[str]) -> dict[str, FactorMetrics]:
        """Serial in-process evaluation (threads were a measured net loss)."""
        factor_dfs = self._parallel_evaluate_expressions(expressions, 1)
        valid_items = [(expr, df) for expr, df in factor_dfs.items() if df is not None]
        if not valid_items:
            return {
                expr: FactorMetrics(factor_expr=expr, error="Factor evaluation returned None")
                for expr in expressions
            }
        valid_exprs = [expr for expr, _ in valid_items]
        valid_dfs = [df for _, df in valid_items]
        return self._parallel_compute_metrics(valid_exprs, valid_dfs, 1)

    def _parallel_evaluate_expressions(
        self, expressions: list[str], _n_jobs: int
    ) -> dict[str, pd.DataFrame | None]:
        """Evaluate expressions to factor DataFrames (serial, in-process).

        Threads were measured as a net negative here (GIL bound: 4.56 -> 2.84
        f/s), so the in-process path is serial. Real parallelism comes from the
        process pool in :meth:`_evaluate_batch_processes`.
        """
        factor_dfs: dict[str, pd.DataFrame | None] = {}
        for expr in expressions:
            try:
                factor_dfs[expr] = self.evaluate_expression(expr)
            except Exception:
                factor_dfs[expr] = None
        return factor_dfs

    def _parallel_compute_metrics(
        self, expressions: list[str], factor_dfs: list[pd.DataFrame], _n_jobs: int
    ) -> dict[str, FactorMetrics]:
        """Compute metrics for multiple factor DataFrames (serial, in-process)."""
        results: dict[str, FactorMetrics] = {}
        for expr, factor_df in zip(expressions, factor_dfs, strict=False):
            try:
                results[expr] = self._evaluate_single_metric(expr, factor_df)
            except Exception as e:
                results[expr] = FactorMetrics(factor_expr=expr, error=str(e))
        return results

    def _vectorized_config_kwargs(self) -> dict[str, Any]:
        cfg = self.config
        keys = (
            "min_periods", "correlation_method", "cache_size", "use_cache",
            "use_disk_cache", "disk_cache_dir", "batch_size",
        )
        return {k: getattr(cfg, k) for k in keys if hasattr(cfg, k)}

    def _get_process_pool(self, n_jobs: int) -> ProcessPoolExecutor:
        """Return a long-lived worker pool, creating it on first use.

        Creating a fresh pool per call is dominated by the Windows 'spawn'
        cost (interpreter + numpy/pandas import per worker), which made a
        per-call pool slower than serial (measured 0.84x). Reusing one pool
        across batches amortises that cost.
        """
        from concurrent.futures import ProcessPoolExecutor

        pool: ProcessPoolExecutor | None = getattr(self, "_process_pool", None)
        if pool is not None and getattr(self, "_process_pool_jobs", None) == n_jobs:
            return pool
        self.close_process_pool()
        if n_jobs <= 0:
            raise ValueError("n_jobs must be positive")
        workers = n_jobs
        self._process_pool = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_process_init,
            initargs=(self.panel, self.returns_panel, self._vectorized_config_kwargs()),
        )
        self._process_pool_jobs = n_jobs
        return self._process_pool

    def close_process_pool(self) -> None:
        """Shut down the worker pool if one is alive."""
        pool: ProcessPoolExecutor | None = self._process_pool
        if pool is not None:
            pool.shutdown(wait=True)
            self._process_pool = None
            self._process_pool_jobs = None

    def _evaluate_batch_processes(
        self, expressions: list[str], n_jobs: int
    ) -> dict[str, FactorMetrics]:
        """Evaluate + score a batch across reused worker processes."""
        pool = self._get_process_pool(n_jobs)
        results: dict[str, FactorMetrics] = {}
        for expr, metrics, error in pool.map(_process_metrics, expressions, chunksize=1):
            if metrics is not None:
                results[expr] = metrics
            else:
                results[expr] = FactorMetrics(factor_expr=expr, error=error or "worker failed")
        return results

    def _evaluate_single_metric(self, expression: str, factor_df: pd.DataFrame) -> FactorMetrics:
        """Evaluate metrics for a single factor DataFrame using cached factor values.

        Bypasses set_data to preserve cache, computes metrics directly from factor values.
        """
        factor_values = factor_df.values
        returns_values = self.returns_panel.loc[factor_df.index, factor_df.columns].values

        # Vectorized metric core (row-wise numpy) instead of per-date loops.
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as fm

        mp = getattr(self.config, "min_periods", 20)
        method = getattr(self.config, "correlation_method", "spearman")
        factor_rank, returns_rank = self._metric_ranks(
            factor_df, factor_values, returns_values, method, fm
        )
        icir = fm.compute_icir(
            factor_values, returns_values, min_periods=mp, method=method,
            factor_rank=factor_rank, returns_rank=returns_rank,
        )
        stability = fm.compute_stability(
            factor_values, returns_values, min_periods=mp, method=method,
            factor_rank=factor_rank, returns_rank=returns_rank,
        )
        decay = fm.compute_decay(
            factor_values, returns_values, min_periods=mp, method=method,
            factor_rank=factor_rank, returns_rank=returns_rank,
        )
        turnover = fm.compute_turnover(
            factor_values, min_periods=10, factor_rank=factor_rank,
        )

        return FactorMetrics(
            factor_expr=expression,
            icir=icir,
            stability=stability,
            decay=decay,
            turnover=turnover,
            fitness=icir,
            error=None,
        )

    def _metric_ranks(
        self,
        factor_df: pd.DataFrame,
        factor_values: np.ndarray,
        returns_values: np.ndarray,
        method: str,
        fm: Any,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Compute each required rank once, reusing the full returns rank.

        A sliced factor has a different cross-section, so it deliberately
        bypasses the full-panel cache instead of silently using the wrong rank.
        Turnover is always Spearman-based, even when IC uses Pearson.
        """
        factor_rank = fm._rank_rows(factor_values)
        if method != "spearman":
            return factor_rank, None

        full_panel = (
            factor_df.index.equals(self.returns_panel.index)
            and factor_df.columns.equals(self.returns_panel.columns)
        )
        if not full_panel:
            return factor_rank, fm._rank_rows(returns_values)
        if self._returns_rank is None:
            self._returns_rank = fm._rank_rows(returns_values)
        return factor_rank, self._returns_rank

    def _apply_statistical_correction(
        self,
        results: dict[str, FactorMetrics],
        method: str,
        alpha: float,
    ) -> None:
        """Apply multiple testing correction to results."""
        from quant.factors.mining.gp_v2.statistics.multiple_testing import (
            p_value_from_icir,
        )
        from quant.services.advanced_mining.statistical_corrections import (
            apply_multiple_testing_correction,
        )

        p_values = []
        expr_list = list(results.keys())
        n_periods = int(getattr(self.returns_panel, "shape", (0,))[0] or 0)
        for expr in expr_list:
            metrics = results[expr]
            if metrics.error or metrics.icir == 0:
                p_values.append(1.0)
            else:
                p_values.append(p_value_from_icir(metrics.icir, n_periods))

        rejected, threshold = apply_multiple_testing_correction(
            p_values, method=method, alpha=alpha
        )

        for expr, rej, p_val in zip(expr_list, rejected, p_values, strict=False):
            metrics = results[expr]
            metrics.correction_rejected = rej
            metrics.correction_threshold = threshold
            metrics.correction_p_value = p_val
            if not rej:
                metrics.fitness *= 0.5
                metrics.icir *= 0.5
                metrics.stability *= 0.5

    def get_factor_values(self, expression: str) -> pd.DataFrame:
        """Get cached factor values for an expression."""
        from quant.factors.mining.canonical import normalize_expression

        normalized = normalize_expression(expression, allowed_features=self.panel)
        key = self._canonical_cache_keys.get(normalized.ast_hash, expression)
        return self._factor_cache.get(key)

    def clear_cache(self) -> None:
        """Clear all cached factor values."""
        self._factor_cache.clear()
        self._canonical_cache_keys.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        self.vec_evaluator.clear_cache()
        if self._panel_cache is not None:
            self._panel_cache.clear_memory()  # keep the shared disk cache

    def warmup_cache(
        self, expressions: list[str] | None = None, n_jobs: int = 2
    ) -> dict[str, bool]:
        """
        Pre-warm expression cache by evaluating common factor expressions.

        Args:
            expressions: Custom expressions to warm up (uses default if None)
            n_jobs: Number of parallel jobs for warmup

        Returns:
            Dict mapping expression to success status
        """
        if expressions is None:
            expressions = self._WARMUP_EXPRESSIONS
        results: dict[str, bool] = {}

        # Filter to only expressions that can be evaluated (features exist in panel)
        valid_exprs: list[str] = []
        for expr in expressions:
            try:
                # Quick check: parse and validate
                node = parse_expression(expr)
                validate_expression(node)
                issues = detect_lookahead(node)
                if not issues:
                    valid_exprs.append(expr)
            except Exception:
                pass

        if not valid_exprs:
            return {}

        # Evaluate in parallel
        from concurrent.futures import ThreadPoolExecutor, as_completed

        max_workers = n_jobs if n_jobs > 0 else None
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_expr = {
                executor.submit(self.evaluate_expression, expr): expr
                for expr in valid_exprs
            }
            for future in as_completed(future_to_expr):
                expr = future_to_expr[future]
                try:
                    future.result()
                    results[expr] = True
                except Exception:
                    results[expr] = False

        return results

# Convenience function for quick evaluation
def evaluate_expression(
    expression: str,
    panel: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame | None = None,
    config: VectorizedConfig | None = None
) -> tuple[pd.DataFrame, FactorMetrics]:
    """
    Convenience function to evaluate a single expression and compute metrics.

    Returns:
        Tuple of (factor DataFrame, FactorMetrics)
    """
    evaluator = UnifiedEvaluator(panel, returns_panel, config)
    factor_df = evaluator.evaluate_expression(expression)
    metrics = evaluator.compute_metrics(expression)
    return factor_df, metrics

# Batches smaller than this are not worth the process spawn cost.
_MIN_PROCESS_BATCH = 8

# Per-worker state, filled by the pool initializer. Module level so it can be
# pickled under the Windows 'spawn' start method.
_PROCESS_STATE: dict[str, Any] = {}

# Emit the "pool unavailable" warning at most once per process.
_PROCESS_WARNED = False


def _process_init(
    panel: dict[str, pd.DataFrame], returns_panel: pd.DataFrame, config_kwargs: dict[str, Any]
) -> None:
    """Pool initializer: build one evaluator per worker process."""
    _PROCESS_STATE["evaluator"] = UnifiedEvaluator(
        panel, returns_panel, VectorizedConfig(**config_kwargs)
    )


def _process_metrics(expression: str) -> tuple[str, FactorMetrics | None, str | None]:
    """Worker entry point: evaluate one expression and return its metrics."""
    evaluator = _PROCESS_STATE.get("evaluator")
    if evaluator is None:
        return expression, None, "worker not initialised"
    try:
        factor_df = evaluator.evaluate_expression(expression)
        return expression, evaluator._evaluate_single_metric(expression, factor_df), None
    except Exception as exc:
        return expression, None, str(exc)


__all__ = [
    'FactorMetrics',
    'UnifiedEvaluator',
    'VectorizedConfig',
    'evaluate_expression',
    'evaluate_final_panel_metrics',
    'evaluate_panel_validation',
]


def _ic_p_value(icir: float, n_periods: int) -> float:
    """Two-sided IC t-test with conservative handling of degenerate series."""
    if n_periods <= 1 or not np.isfinite(icir) or abs(icir) <= 1e-12:
        return 1.0
    from scipy import stats

    t_stat = abs(float(icir)) * float(np.sqrt(n_periods))
    return float(2 * stats.t.sf(t_stat, n_periods - 1))


def evaluate_final_panel_metrics(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate one untouched panel using signed daily cross-sectional Rank IC."""
    from quant.factors.mining.diagnostics import evaluate_factor_diagnostics

    diagnostics = evaluate_factor_diagnostics(
        factor_panel,
        forward_returns,
        factor_name="candidate",
        validation_ratio=0.3,
    )
    return {
        "ic_mean": float(diagnostics.ic_mean),
        "icir": float(diagnostics.icir),
        "n_periods": int(diagnostics.n_periods),
        "coverage": float(diagnostics.coverage),
        "turnover": float(diagnostics.turnover),
        "p_value": float(diagnostics.p_value),
    }


def evaluate_panel_validation(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    validation_ratio: float = 0.25,
    cv_folds: int = 5,
    forward_days: int = 1,
) -> dict[str, Any]:
    """Return the single Task 2C IS/OOS/Purged-CV result contract.

    Search-specific fitness remains a proposal heuristic. Promotion decisions
    must use this signed, daily cross-sectional Spearman Rank IC contract and
    minimize turnover, irrespective of which search method returned a factor.
    """
    from quant.factors.mining.diagnostics import (
        evaluate_factor_diagnostics,
        evaluate_factor_purged_cv,
    )

    if forward_days < 1:
        raise ValueError("forward_days must be at least one")
    forward_returns = forward_returns.copy()
    split = max(1, int(len(forward_returns) * (1.0 - validation_ratio)))
    purge_start = max(0, split - forward_days)
    forward_returns.iloc[purge_start:split] = float("nan")

    diagnostics = evaluate_factor_diagnostics(
        factor_panel,
        forward_returns,
        factor_name="candidate",
        validation_ratio=validation_ratio,
    )
    if cv_folds >= 2:
        purged = evaluate_factor_purged_cv(
            factor_panel,
            forward_returns,
            factor_name="candidate",
            n_splits=cv_folds,
            validation_ratio=validation_ratio,
            purge_periods=forward_days,
        )
    else:
        purged = {"fold_results": [], "mean_test_ic": 0.0, "mean_test_icir": 0.0}
    purged["n_folds"] = len(purged.get("fold_results", []))
    return {
        "metric": "panel_rank_ic",
        "rank": "daily_cross_sectional_spearman",
        "forward_days": int(forward_days),
        "turnover_objective": "minimize",
        "turnover": float(diagnostics.turnover),
        "coverage": float(diagnostics.coverage),
        "is": {
            "ic_mean": float(diagnostics.train_ic_mean),
            "icir": float(diagnostics.train_icir),
            "n_periods": int(diagnostics.train_n_periods),
        },
        "oos": {
            "ic_mean": float(diagnostics.validation_ic_mean),
            "icir": float(diagnostics.validation_icir),
            "n_periods": int(diagnostics.validation_n_periods),
            "p_value": _ic_p_value(
                float(diagnostics.validation_icir),
                int(diagnostics.validation_n_periods),
            ),
            "status": str(diagnostics.validation_status),
        },
        "purged_cv": purged,
    }
