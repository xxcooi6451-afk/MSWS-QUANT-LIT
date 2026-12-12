"""Auto Mining Pipeline

Integrates GP v2.0 search with factor library:
- Automatic factor mining
- Multi-stage validation (IS / OOS / Purged CV)
- Auto storage with status tagging
- Periodic revalidation and cleanup
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    from .reporting import FactorReporter
    from .scheduler import FactorMaintenanceScheduler, RevalidationConfig

from quant.factors.mining.cancellation import MiningCancelled

from .code_gen import generate_factor_code
from .correlation import FactorCorrelationFilter
from .lisp_eval import evaluate_lisp_expression
from .models import (
    FactorCategory,
    FactorFormula,
    FactorLineage,
    FactorMetrics,
    FactorParams,
    FactorRecord,
    FactorStatus,
)
from .storage import FactorStorage

try:
    from quant.factors.mining.gp_v2 import GPv2Config
    from quant.factors.mining.gp_v2.unified_search import GPv2UnifiedSearch
    from quant.factors.mining.ic_evaluator import ICReport, evaluate_factor
    from quant.factors.mining.purged_cv import run_purged_kfold_cv, scoring_fn_ic

    GP_V2_AVAILABLE = True
except ImportError as e:
    GP_V2_AVAILABLE = False
    _import_error = str(e)

logger = logging.getLogger(__name__)


def _safe_name(expr: str) -> str:
    """Turn a Lisp expression into a valid Python identifier fragment."""
    out = []
    for ch in expr:
        if ch.isalnum():
            out.append(ch)
        elif ch in "()":
            continue
        else:
            out.append("_")
    name = "".join(out).strip("_")
    while "__" in name:
        name = name.replace("__", "_")
    return name[:40] or "expr"


def _core_rank_key(factor: dict[str, Any]) -> float:
    """Rank candidates by core quality before spending time on extended metrics."""
    oos = abs(float(factor.get("oos_icir") or 0.0))
    icir = abs(float(factor.get("icir") or 0.0))
    return oos if oos > 0 else icir


# Extended-metric key -> FactorMetrics attribute. Every entry is copied only
# when the computed value is not None; ``tiered_returns`` is handled separately
# because an empty dict means "not computed" rather than "zero".
_EXTENDED_FIELD_MAP: tuple[tuple[str, str], ...] = (
    ("long_short_return", "long_short_return"),
    ("max_drawdown", "max_drawdown"),
    ("var_95", "var_95"),
    ("cvar_95", "cvar_95"),
    ("beta_neutral_ic", "beta_neutral_ic"),
    ("beta", "beta"),
    ("turnover_capacity", "turnover_capacity"),
    ("turnover", "turnover"),
    ("crowding_score", "crowding_score"),
    ("half_life", "half_life"),
)


def _long_short_row_returns(
    factor_values: npt.NDArray[np.float64],
    return_values: npt.NDArray[np.float64],
    quantile: float,
) -> npt.NDArray[np.float64]:
    """逐日多空收益（等价改写，实测 57x）。

    原实现对每个交易日各做一次 ``Series.sort_values`` + 两次标签索引 +
    两次均值，300x100 面板实测 **0.35-0.41 s/因子**，是扩展指标里最大的
    单项开销。这里保持**完全相同的选取口径**，只把 pandas 换成 numpy：
    每行先取有效单元，再 ``argsort(kind="quicksort")`` 排序，取最小/最大
    各 k 个求均值。

    为什么不是"整面板一次 argsort"：并列值下"压缩后排序"与"整行用 inf
    填充后排序"给出的并列顺序不同（随机对照 17% 不一致），会让 ``ts_rank``、
    二值信号这类离散因子的多空曲线明显改变（实测 ts_rank 型有 332/400 天
    不同、IC 变化 14%）。逐行压缩后排序与 pandas **逐位一致**。
    """
    n_dates = factor_values.shape[0]
    out = np.full(n_dates, np.nan, dtype=float)
    for i in range(n_dates):
        f_row = factor_values[i]
        r_row = return_values[i]
        idx = np.flatnonzero(np.isfinite(f_row) & np.isfinite(r_row))
        if idx.size < 4:
            continue
        k = max(1, int(idx.size * quantile))
        picked = idx[np.argsort(f_row[idx], kind="quicksort")]
        out[i] = r_row[picked[-k:]].mean() - r_row[picked[:k]].mean()
    return out


@dataclass
class MiningConfig:
    """Mining task configuration"""

    # Search config
    population_size: int = 200
    max_generations: int = 50
    max_depth: int = 6
    n_jobs: int = -1
    random_state: int | None = None
    # Opt in to date-by-date cross-sectional Rank IC on raw feature panels.
    # Keep False until validation uses the same panel semantics (Task 2).
    use_panel_ic: bool = False
    # Optional batch OOF challenger metrics; never trains inside the GP loop.
    use_lightgbm_evaluator: bool = False
    lightgbm_candidate_weight: float = 0.5
    # Optional final holdout, sliced off before search and consumed at most once.
    holdout_fraction: float = 0.0
    forward_days: int = 5

    # Validation config
    n_purged_folds: int = 5
    purge_gap: int = 10
    min_oos_icir: float = 0.1
    min_is_icir: float = 0.15
    min_stability: float = 0.4
    max_decay_auc: float = 0.8

    # Entry thresholds
    entry_icir: float = 0.2
    entry_stability: float = 0.5
    entry_p_value: float = 0.05
    entry_composite: float = 0.4

    # Extended metrics (tiered / tail / beta-neutral / capacity / crowding)
    extended_metrics: bool = True
    # Extended metrics cost ~10s per factor (see
    # docs/audit/FACTOR_THROUGHPUT_BASELINE_2026.md). When >0 only the top-N
    # candidates by core composite score get them; the rest keep core metrics.
    # 0 preserves the historical behaviour (every validated candidate).
    extended_metrics_top_n: int = 0

    # Multiple-testing correction across the candidate batch
    correction_method: str | None = "bh_fdr"  # none/bonferroni/holm/bh_fdr/by_fdr
    correction_alpha: float = 0.05
    drop_failed_correction: bool = False

    # Template seeding (gp_v2 registry templates translated to Lisp)
    use_templates: bool = False
    template_names: list[str] | None = None

    # In-search orthogonalisation (prune correlated elites each generation)
    dedup_in_search: bool = False
    dedup_in_search_threshold: float = 0.9
    # （μ+λ）存活选择：保留父代中仍优秀的个体，避免每代整体换血导致种群
    # 唯一表达式数持续下降。实测等评估预算下更优（见 FACTOR_MINING_ENHANCEMENT_2026 §8）。
    use_environmental_selection: bool = True

    # Reward-driven operator selection (Phase 3 自适应算子选择)
    use_adaptive_operator_selection: bool = False
    operator_selection_strategy: str = "sab"  # sab / ucb / ap

    # Early stopping: wall-clock budget and/or convergence detection.
    # Disabled by default (None / 0) so existing behaviour is unchanged.
    time_budget_seconds: float | None = None
    convergence_patience: int = 0
    convergence_min_improvement: float = 1e-4
    convergence_window: int = 0

    # Distributed evaluation / cache (opt-in; falls back gracefully)
    use_ray: bool = False
    use_redis: bool = False
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    # Storage
    db_path: str = "./data/factor_library.db"
    results_dir: str = "./results/auto_mining"

    # Runtime control
    max_factors_per_run: int = 20
    revalidate_interval_days: int = 30
    max_workers: int = 4

    # Deduplication
    enable_dedup: bool = True
    dedup_threshold: float = 0.8
    dedup_method: str = "spearman"

    # Checkpoint / incremental mining
    enable_checkpoint: bool = True
    checkpoint_dir: str = "./cache/gp_v2/checkpoints"
    checkpoint_every: int = 5
    resume: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


_TRUST_UNKNOWN: dict[str, str] = {"status": "UNKNOWN"}


def ensure_trust_metadata(metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """P1-4：落库结果必须带 purged-CV / multiple-testing 摘要，缺则显式 UNKNOWN。"""
    meta = dict(metadata or {})
    purged = meta.get("purged_cv")
    if not isinstance(purged, dict) or not purged:
        meta["purged_cv"] = dict(_TRUST_UNKNOWN)
    elif "status" not in purged:
        meta["purged_cv"] = {**purged, "status": "ok"}

    mt = meta.get("multiple_testing")
    if not isinstance(mt, dict) or not mt:
        corr = meta.get("correction")
        if isinstance(corr, dict) and corr:
            status = "UNKNOWN" if corr.get("error") else "ok"
            if (corr.get("method") or "none").lower() == "none":
                status = "UNKNOWN"
            meta["multiple_testing"] = {
                "status": status,
                **{
                    k: corr[k]
                    for k in (
                        "method",
                        "alpha",
                        "n_tests",
                        "n_survived",
                        "error",
                    )
                    if k in corr
                },
            }
        else:
            meta["multiple_testing"] = dict(_TRUST_UNKNOWN)
    elif "status" not in mt:
        meta["multiple_testing"] = {**mt, "status": "ok"}
    return meta


@dataclass
class MiningTask:
    """Mining task record"""

    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    config: MiningConfig = field(default_factory=MiningConfig)
    status: str = "pending"
    panel: Any = None
    forward_returns: Any = None
    holdout_panel: Any = None
    holdout_forward_returns: Any = None
    lightgbm_oof_predictions: Any = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    discovered_factors: list[str] = field(default_factory=list)
    validated_factors: list[str] = field(default_factory=list)
    stored_factors: list[str] = field(default_factory=list)
    error_message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            k: v
            for k, v in self.__dict__.items()
            if k
            not in (
                "panel",
                "forward_returns",
                "holdout_panel",
                "holdout_forward_returns",
                "lightgbm_oof_predictions",
                "config",
            )
        }
        d["config"] = self.config.to_dict()
        d["metadata"] = ensure_trust_metadata(self.metadata)
        if self.started_at:
            d["started_at"] = self.started_at.isoformat()
        if self.completed_at:
            d["completed_at"] = self.completed_at.isoformat()
        return d


class AutoMiningPipeline:
    """Automated factor mining pipeline"""

    def __init__(self, config: MiningConfig | None = None):
        self.config = config or MiningConfig()
        self.storage = FactorStorage(self.config.db_path)
        self._task_lock = threading.Lock()
        self._tasks: dict[str, MiningTask] = {}
        self._running = False
        self._executor: ThreadPoolExecutor | None = None
        #: Optional ``callable(generation, max_generations)`` forwarded into the
        #: GP search so callers can report progress for long runs.
        self.progress_callback: Callable[[int, int], None] | None = None
        Path(self.config.results_dir).mkdir(parents=True, exist_ok=True)

    def create_task(
        self,
        panel: Any,
        forward_returns: Any,
        config: MiningConfig | None = None,
        lightgbm_oof_predictions: Any = None,
    ) -> MiningTask:
        task = MiningTask(
            config=config or self.config,
            panel=panel,
            forward_returns=forward_returns,
            lightgbm_oof_predictions=lightgbm_oof_predictions,
        )
        with self._task_lock:
            self._tasks[task.task_id] = task
        return task

    def run_task(self, task_id: str, async_mode: bool = False) -> MiningTask:
        with self._task_lock:
            task = self._tasks.get(task_id)
        if not task:
            raise ValueError("Task not found: " + task_id)
        if async_mode:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers)
            self._executor.submit(self._run_mining, task)
            return task
        return self._run_mining(task)

    def _run_mining(self, task: MiningTask) -> MiningTask:
        task.status = "running"
        task.started_at = datetime.now()

        def _validate_config() -> None:
            if task.config.use_lightgbm_evaluator and not task.config.use_panel_ic:
                raise ValueError("LightGBM evaluation requires use_panel_ic=True")

        try:
            _validate_config()
            self._split_final_holdout(task)
            logger.info("Task %s: Starting GP v2.0 search...", task.task_id)
            search_results = self._run_search(task)
            # 记录搜索提出的原始候选，便于区分"提出"与"通过校验"。
            # 此前该字段一直为空（会原样写进任务记录，对外表现为 0）。
            task.discovered_factors = [
                str(getattr(r, "expression", r)) for r in search_results
            ]
            logger.info(
                "Task %s: Validating %d factors...", task.task_id, len(search_results)
            )
            validated = self._validate_factors(task, search_results)
            logger.info(
                "Task %s: Applying multiple-testing correction...", task.task_id
            )
            validated = self._apply_multiple_testing_correction(task, validated)
            promotion = self._production_candidates(task, validated)
            promotion = self._evaluate_final_holdout(task, promotion)
            logger.info("Task %s: Scoring and grading...", task.task_id)
            scored = self._score_and_grade(task, promotion)
            if task.config.enable_dedup and scored:
                logger.info(
                    "Task %s: Deduplicating %d factors...", task.task_id, len(scored)
                )
                scored = self._dedup_factors(task, scored)
            logger.info("Task %s: Storing %d factors...", task.task_id, len(scored))
            stored = self._store_factors(task, scored)
            task.stored_factors = stored
            task.validated_factors = [f.factor_id for f in scored]
            task.status = "completed"
            task.completed_at = datetime.now()
            self._save_task_record(task)
            logger.info(
                "Task %s: Completed. Stored %d factors.", task.task_id, len(stored)
            )
        except MiningCancelled:
            task.status = "cancelled"
            task.error_message = "cancelled_by_user"
            task.completed_at = datetime.now()
            self._save_task_record(task)
            raise
        except Exception as e:
            task.status = "failed"
            task.error_message = str(e)
            task.completed_at = datetime.now()
            logger.exception("Task %s failed", task.task_id)
            self._save_task_record(task)
            raise
        return task

    def _run_search(self, task: MiningTask) -> list[Any]:
        if not GP_V2_AVAILABLE:
            raise RuntimeError("GP v2.0 not available")
        cfg = task.config

        checkpoint_path = None
        if cfg.enable_checkpoint:
            sig = self._run_signature(task)
            checkpoint_path = str(Path(cfg.checkpoint_dir) / ("gpv2_" + sig + ".json"))

        vec_config = self._vectorized_config(cfg)
        gp_config = GPv2Config(
            population_size=cfg.population_size,
            max_generations=cfg.max_generations,
            max_depth=cfg.max_depth,
            n_jobs=cfg.n_jobs,
            use_panel_ic=cfg.use_panel_ic,
            vectorized_config=vec_config,
            checkpoint_path=checkpoint_path,
            checkpoint_every=cfg.checkpoint_every,
            resume_from_checkpoint=cfg.resume,
            use_templates=cfg.use_templates,
            template_names=cfg.template_names,
            dedup_in_search=cfg.dedup_in_search,
            dedup_threshold=cfg.dedup_in_search_threshold,
            use_adaptive_operator_selection=cfg.use_adaptive_operator_selection,
            use_environmental_selection=cfg.use_environmental_selection,
            operator_selection_strategy=cfg.operator_selection_strategy,
            time_budget_seconds=cfg.time_budget_seconds,
            convergence_patience=cfg.convergence_patience,
            convergence_min_improvement=cfg.convergence_min_improvement,
            convergence_window=cfg.convergence_window,
        )
        searcher = GPv2UnifiedSearch(
            panel=task.panel,
            forward_returns=task.forward_returns,
            population_size=cfg.population_size,
            max_generations=cfg.max_generations,
            max_depth=cfg.max_depth,
            n_jobs=cfg.n_jobs,
            random_state=cfg.random_state,
            gp_config=gp_config,
        )
        searcher.progress_callback = self.progress_callback
        searcher.search()
        task.metadata["trial_ledger"] = searcher.get_trial_ledger()
        return searcher.get_best_factors(cfg.max_factors_per_run)

    @staticmethod
    def _env_flag(name: str, default: bool = False) -> bool:
        """Read a boolean flag from the environment."""
        val = os.environ.get(name)
        if val is None:
            return default
        return val.strip().lower() not in ("0", "false", "no", "")

    def _vectorized_config(self, cfg):
        """Build a VectorizedConfig from MiningConfig plus env overrides.

        Ray / Redis are opt-in. When the backing service is unavailable the
        evaluator falls back to threads + local cache on its own.
        """
        use_ray = cfg.use_ray or self._env_flag("VIBE_GP_USE_RAY", False)
        use_redis = cfg.use_redis or self._env_flag("VIBE_GP_USE_REDIS", False)
        try:
            from quant.factors.mining.gp_v2.evaluation.vectorized_eval import (
                VectorizedConfig,
            )

            return VectorizedConfig(
                n_jobs=cfg.n_jobs,
                use_ray=use_ray,
                use_redis=use_redis,
                redis_host=cfg.redis_host,
                redis_port=cfg.redis_port,
                redis_db=cfg.redis_db,
            )
        except Exception:
            return None

    @staticmethod
    def _run_signature(task: MiningTask) -> str:
        """Stable signature for a mining run (used for checkpoint reuse)."""
        import hashlib

        cfg = task.config
        provenance = (task.metadata or {}).get("data_provenance") or {}
        search_fields = (
            "population_size",
            "max_generations",
            "max_depth",
            "random_state",
            "use_panel_ic",
            "use_lightgbm_evaluator",
            "lightgbm_candidate_weight",
            "holdout_fraction",
            "forward_days",
            "use_templates",
            "template_names",
            "dedup_in_search",
            "dedup_in_search_threshold",
            "use_adaptive_operator_selection",
            "operator_selection_strategy",
            "use_environmental_selection",
            "time_budget_seconds",
            "convergence_patience",
            "convergence_min_improvement",
            "convergence_window",
        )
        payload = {
            "run_key": str(getattr(task, "run_key", "") or ""),
            "source_data_fingerprint": provenance.get("data_fingerprint", ""),
            "development_fingerprint": AutoMiningPipeline._development_fingerprint(
                task
            ),
            "search": {name: getattr(cfg, name, None) for name in search_fields},
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]

    @staticmethod
    def _development_fingerprint(task: MiningTask) -> str:
        """Fingerprint the exact features and labels visible to the search."""
        cached = (task.metadata or {}).get("development_fingerprint")
        if cached:
            return str(cached)
        if task.panel is None or task.forward_returns is None:
            return ""
        import hashlib

        from quant.common.reproducibility import frame_fingerprint, panel_fingerprint

        panel_fp = (
            panel_fingerprint(task.panel)
            if isinstance(task.panel, dict)
            else frame_fingerprint(task.panel)
        )
        returns_fp = frame_fingerprint(task.forward_returns)
        value = hashlib.sha256((panel_fp + returns_fp).encode("ascii")).hexdigest()
        task.metadata["development_fingerprint"] = value
        return value

    @staticmethod
    def _to_series(obj) -> pd.Series:
        if isinstance(obj, pd.DataFrame):
            return obj.mean(axis=1)
        if isinstance(obj, pd.Series):
            return obj
        return pd.Series(obj)

    def _get_close_series(self, panel) -> pd.Series:
        """Extract close series from panel"""
        close = panel.get("close") if isinstance(panel, dict) else panel
        return self._to_series(close)

    @staticmethod
    def _p_value_from_report(report) -> float:
        """Derive a two-sided p-value from an ICReport's t-statistic."""
        t_stat = getattr(report, "t_stat", 0.0) or 0.0
        n = getattr(report, "n_periods", 0) or 0
        if n < 3 or t_stat == 0.0:
            return 1.0
        try:
            from scipy import stats as _stats

            return float(2.0 * (1.0 - _stats.t.cdf(abs(t_stat), df=n - 1)))
        except Exception:
            return 1.0

    def _get_factor_data(self, panel, index) -> dict[str, pd.Series]:
        """Build the feature dict used to evaluate Lisp expressions."""
        data = {}
        if isinstance(panel, dict):
            for key in ("close", "volume", "open", "high", "low", "vwap", "turnover"):
                if key in panel and panel[key] is not None:
                    data[key] = self._to_series(panel[key]).reindex(index)
            if "close" not in data:
                first = next(iter(panel.values()))
                data["close"] = self._to_series(first).reindex(index)
        else:
            data["close"] = self._to_series(panel).reindex(index)
        # Fall back so every referenced feature exists
        for key in ("volume", "open", "high", "low", "vwap", "turnover"):
            if key not in data:
                data[key] = data["close"]
        return data

    @staticmethod
    def _get_target_series(forward_returns, index) -> pd.Series:
        """Target series aligned with GP v2.0 fitness (cross-sectional mean)."""
        if isinstance(forward_returns, pd.DataFrame):
            return forward_returns.mean(axis=1).reindex(index)
        if isinstance(forward_returns, pd.Series):
            return forward_returns.reindex(index)
        return pd.Series(forward_returns, index=index)

    # ------------------------------------------------------- extended metrics
    @staticmethod
    def _extract_panels(panel, index):
        """Return {feature_name: DataFrame(dates x assets)} for known features."""
        out = {}
        if isinstance(panel, dict):
            for key in ("close", "volume", "open", "high", "low", "vwap", "turnover"):
                val = panel.get(key)
                if isinstance(val, pd.DataFrame):
                    out[key] = val.reindex(index)
        else:
            if isinstance(panel, pd.DataFrame):
                out["close"] = panel.reindex(index)
        return out

    def _get_factor_panel(self, expr: str, panel, index):
        """Evaluate a Lisp expression per asset to build a dates x assets panel.

        GP v2.0 searches on the cross-sectional mean series; extended metrics
        are defined on panels, so we re-evaluate the expression against each
        asset's own feature history.
        """
        feature_panels = self._extract_panels(panel, index)
        if "close" not in feature_panels:
            return None
        assets = feature_panels["close"].columns
        columns = {}
        for asset in assets:
            asset_data = {}
            for fname, fdf in feature_panels.items():
                if asset in fdf.columns:
                    asset_data[fname] = np.asarray(fdf[asset].values, dtype=float)
            if "close" not in asset_data:
                continue
            try:
                vals = evaluate_lisp_expression(expr, asset_data)
                columns[asset] = np.asarray(vals, dtype=float)
            except Exception:
                continue
        if not columns:
            return None
        fpanel = pd.DataFrame(columns, index=index)
        return fpanel.reindex(index)

    @staticmethod
    def _long_short_returns(factor_panel, fwd_panel, quantile: float = 0.2):
        """Daily long-short portfolio return series from a factor panel."""
        if factor_panel is None or fwd_panel is None:
            return None
        common_dates = factor_panel.index.intersection(fwd_panel.index)
        common_assets = factor_panel.columns.intersection(fwd_panel.columns)
        if len(common_dates) < 20 or len(common_assets) < 4:
            return None
        fp = factor_panel.loc[common_dates, common_assets].to_numpy(dtype=float)
        rp = fwd_panel.loc[common_dates, common_assets].to_numpy(dtype=float)
        values = _long_short_row_returns(fp, rp, quantile)
        return pd.Series(values, index=common_dates).dropna()

    def _compute_extended_metrics(
        self,
        expr,
        panel,
        forward_returns,
        index,
        crowding_panel=None,
        factor_name=None,
        beta_cache=None,
    ):
        """Best-effort extended metrics. Any failure degrades to None.

        Args:
            crowding_panel: optional (dates x factors) frame whose columns are
                peer factor mean-series, used for crowding comparison.
            factor_name: the column name of ``expr`` inside ``crowding_panel``.
            beta_cache: ``rolling_beta_panel`` 结果，整批因子复用。
        """
        result = {}
        try:
            from quant.factors.mining.gp_v2.extended_eval import (
                analyze_crowding_overlap,
                analyze_tail_performance,
                analyze_tiered_returns,
                analyze_turnover_capacity,
            )
        except Exception as e:
            logger.debug("extended_eval unavailable: %s", e)
            return result

        factor_panel = self._get_factor_panel(expr, panel, index)
        if factor_panel is None or factor_panel.dropna(how="all").empty:
            return result

        fwd_panel = None
        if isinstance(forward_returns, pd.DataFrame):
            fwd_panel = forward_returns.reindex(index)[factor_panel.columns]
        else:
            return result

        # 1. Tiered / quantile returns
        try:
            tiered = analyze_tiered_returns(factor_panel, fwd_panel)
            if tiered:
                base_key = min(tiered.keys())
                tr = tiered[base_key]
                result["long_short_return"] = float(
                    getattr(tr, "ls_return", 0.0) or 0.0
                )
                qmap = {}
                for qs in getattr(tr, "quantile_stats", []) or []:
                    qmap[f"Q{getattr(qs, 'quantile', 0)}"] = float(
                        getattr(qs, "mean_return", 0.0) or 0.0
                    )
                result["tiered_returns"] = qmap
                hl = getattr(tr, "decay_half_life", None)
                if hl is not None:
                    result["half_life"] = int(hl)
        except Exception as e:
            logger.debug("tiered returns failed for %s: %s", expr[:30], e)

        # 2. Tail metrics on the long-short series
        try:
            ls = self._long_short_returns(factor_panel, fwd_panel)
            if ls is not None and len(ls) >= 20:
                tail = analyze_tail_performance(ls)
                result["max_drawdown"] = float(
                    getattr(tail, "max_drawdown", 0.0) or 0.0
                )
                var_results = getattr(tail, "var_results", []) or []
                if var_results:
                    v0 = var_results[0]
                    result["var_95"] = float(getattr(v0, "var", 0.0) or 0.0)
                    result["cvar_95"] = float(getattr(v0, "cvar", 0.0) or 0.0)
        except Exception as e:
            logger.debug("tail metrics failed for %s: %s", expr[:30], e)

        # 3. Beta-neutral IC
        result.update(
            self._beta_neutral_metrics(factor_panel, fwd_panel, beta_cache, expr)
        )

        # 4. Turnover capacity
        try:
            feature_panels = self._extract_panels(panel, index)
            price_panel = feature_panels.get("close")
            volume_panel = feature_panels.get("volume")
            if price_panel is not None:
                tc = analyze_turnover_capacity(factor_panel, price_panel, volume_panel)
                cap = getattr(tc, "capacity", None)
                if cap is not None:
                    result["turnover_capacity"] = float(
                        getattr(cap, "max_aum", 0.0) or 0.0
                    )
                avg_to = getattr(tc, "avg_turnover", None)
                if avg_to is not None:
                    result["turnover"] = float(avg_to)
        except Exception as e:
            logger.debug("turnover capacity failed for %s: %s", expr[:30], e)

        # 5. Crowding against peer factors in the same batch.
        # analyze_crowding_overlap expects a (dates x factors) frame whose
        # columns are factor names, so a batch-level peer panel is required:
        # a single factor has nothing to compare against.
        if (
            crowding_panel is not None
            and factor_name is not None
            and factor_name in crowding_panel.columns
        ):
            try:
                peers = [c for c in crowding_panel.columns if c != factor_name]
                if peers:
                    crowd = analyze_crowding_overlap(
                        crowding_panel, factor_name, peers[:20]
                    )
                    if crowd is not None:
                        result["crowding_score"] = float(
                            getattr(crowd, "overall_crowding_score", 0.0) or 0.0
                        )
            except Exception as e:
                logger.debug("crowding failed for %s: %s", expr[:30], e)

        return result

    @staticmethod
    def _evaluate_expression_panel(expr: str, panel, index, assets):
        """Evaluate GPv2 Lisp on raw date-by-asset feature matrices."""
        from quant.factors.mining.gp_v2.initialization.heuristic_seeding import (
            ExpressionTree,
        )

        required = ("close", "volume", "open", "high", "low", "vwap", "turnover")
        if not isinstance(panel, dict):
            raise TypeError("Panel validation requires raw feature DataFrames")
        missing = [
            name for name in required if not isinstance(panel.get(name), pd.DataFrame)
        ]
        if missing:
            raise ValueError(
                "Panel validation is missing raw features: " + ", ".join(missing)
            )
        data = {
            name: panel[name].reindex(index=index, columns=assets) for name in required
        }
        values = np.asarray(ExpressionTree.from_lisp(expr).evaluate(data), dtype=float)
        expected = (len(index), len(assets))
        if values.shape != expected:
            raise ValueError(
                f"Expression panel shape {values.shape} does not match {expected}"
            )
        return pd.DataFrame(values, index=index, columns=assets)

    @staticmethod
    def _panel_ic_report(factor_panel, forward_returns, name: str) -> ICReport:
        """Build the legacy report shape from the canonical panel scorer."""
        score = scoring_fn_ic(factor_panel, forward_returns, include_details=True)
        return ICReport(
            factor_name=name,
            ic_mean=score["ic_mean"],
            ic_std=score["ic_std"],
            icir=score["icir"],
            t_stat=score["t_stat"],
            abs_ic_mean=abs(score["ic_mean"]),
            n_periods=score["n_periods"],
        )

    def _split_final_holdout(self, task: MiningTask) -> None:
        """Remove the final holdout before any search or candidate validation."""
        fraction = float(getattr(task.config, "holdout_fraction", 0.0) or 0.0)
        if fraction <= 0 or task.holdout_panel is not None:
            return
        if not 0.0 < fraction < 0.5:
            raise ValueError("holdout_fraction must be between 0 and 0.5")
        task.metadata.pop("development_fingerprint", None)
        close = task.panel.get("close") if isinstance(task.panel, dict) else task.panel
        if not isinstance(close, pd.DataFrame) or not isinstance(
            task.forward_returns, pd.DataFrame
        ):
            raise TypeError("Final holdout requires DataFrame panel and returns")
        n = len(close)
        n_holdout = int(n * fraction)
        split = n - n_holdout
        if split < 45 or n_holdout < 15:
            raise ValueError("Insufficient samples for development and final holdout")

        import hashlib

        from quant.common.reproducibility import (
            frame_fingerprint,
            panel_fingerprint,
        )

        panel_fp = (
            panel_fingerprint(task.panel)
            if isinstance(task.panel, dict)
            else frame_fingerprint(task.panel)
        )
        returns_fp = frame_fingerprint(task.forward_returns)
        holdout_id = hashlib.sha256(
            (panel_fp + returns_fp).encode("ascii")
        ).hexdigest()[:20]

        original_panel = task.panel
        original_returns = task.forward_returns
        forward_days = max(0, int(getattr(task.config, "forward_days", 5) or 0))
        if isinstance(original_panel, dict):
            task.holdout_panel = {
                key: value.iloc[split:].copy()
                if isinstance(value, pd.DataFrame)
                else value
                for key, value in original_panel.items()
            }
            task.panel = {
                key: value.iloc[:split].copy()
                if isinstance(value, pd.DataFrame)
                else value
                for key, value in original_panel.items()
            }
        else:
            task.holdout_panel = original_panel.iloc[split:].copy()
            task.panel = original_panel.iloc[:split].copy()
        development_returns = original_returns.iloc[:split].copy()
        purged_labels = min(forward_days, len(development_returns))
        if purged_labels:
            development_returns.iloc[-purged_labels:] = np.nan
        task.holdout_forward_returns = original_returns.iloc[split:].copy()
        task.forward_returns = development_returns
        task.metadata["final_holdout"] = {
            "status": "reserved",
            "holdout_id": holdout_id,
            "development_samples": split,
            "holdout_samples": n_holdout,
            "forward_days": forward_days,
            "boundary_purged_labels": purged_labels,
        }
        AutoMiningPipeline._development_fingerprint(task)

    def _evaluate_final_holdout(
        self, task: MiningTask, factors: list[dict]
    ) -> list[dict]:
        """Evaluate promotion candidates through a persistent one-shot guard."""
        if task.holdout_panel is None or not factors:
            return factors
        from quant.common.reproducibility import FinalHoldoutGuard

        meta = task.metadata["final_holdout"]
        state_path = (
            Path(self.config.results_dir)
            / "holdouts"
            / (str(meta["holdout_id"]) + ".json")
        )

        def evaluate():
            for factor in factors:
                expr = factor["expression"]
                if task.config.use_panel_ic:
                    close = task.holdout_panel["close"]
                    values = self._evaluate_expression_panel(
                        expr, task.holdout_panel, close.index, close.columns
                    )
                    report = self._panel_ic_report(
                        values, task.holdout_forward_returns, expr
                    )
                else:
                    close_series = self._get_close_series(task.holdout_panel)
                    data = self._get_factor_data(task.holdout_panel, close_series.index)
                    values = evaluate_lisp_expression(
                        expr, {k: np.asarray(v, dtype=float) for k, v in data.items()}
                    )
                    series = pd.Series(
                        np.asarray(values, dtype=float), index=close_series.index
                    )
                    target = self._get_target_series(
                        task.holdout_forward_returns, close_series.index
                    )
                    report = evaluate_factor(series, target)
                factor["holdout_report"] = report
                factor["holdout_icir"] = float(report.icir or 0.0)
            return True

        FinalHoldoutGuard(state_path).evaluate_once(meta["holdout_id"], evaluate)
        passed = [
            factor
            for factor in factors
            if factor["holdout_icir"] >= task.config.min_oos_icir
        ]
        for factor in factors:
            factor["holdout_passed"] = factor in passed
        meta.update(
            {
                "status": "evaluated",
                "n_evaluated": len(factors),
                "n_passed": len(passed),
            }
        )
        return passed

    def _validate_factors(self, task: MiningTask, factors: list[Any]) -> list[dict]:
        """Validate factors: IS (in-sample) + OOS (out-of-sample) + Purged CV.

        GP v2.0 evaluates on the cross-sectional mean series, so validation is
        performed on that same series with a time-based IS/OOS split and a
        purged K-Fold cross-validation for overfitting control.
        """
        cfg = task.config
        if cfg.use_panel_ic:
            return self._validate_factors_panel(task, factors)
        validated = []
        close_series = self._get_close_series(task.panel)
        factor_data = self._get_factor_data(task.panel, close_series.index)
        fwd = self._get_target_series(task.forward_returns, close_series.index)

        n = len(close_series)
        split = int(n * 0.7)
        if split < 30 or (n - split) < 15:
            logger.warning("Insufficient samples for IS/OOS split: n=%d", n)
            return validated

        for r in factors:
            expr = r.expression
            base = {
                "expression": expr,
                "icir": r.icir,
                "stability": r.stability,
                "decay": r.decay,
                "turnover": r.turnover,
                "fitness": r.fitness,
            }
            try:
                factor_values = evaluate_lisp_expression(
                    expr,
                    {k: np.asarray(v, dtype=float) for k, v in factor_data.items()},
                )
                factor_series = pd.Series(
                    np.asarray(factor_values, dtype=float),
                    index=close_series.index,
                    name=expr,
                )

                # In-sample / out-of-sample
                is_factor = factor_series.iloc[:split]
                is_fwd = fwd.iloc[:split]
                oos_factor = factor_series.iloc[split:]
                oos_fwd = fwd.iloc[split:]

                is_report = evaluate_factor(is_factor, is_fwd)
                oos_report = evaluate_factor(oos_factor, oos_fwd)

                is_icir = is_report.icir or 0.0
                oos_icir = oos_report.icir or 0.0
                p_value = self._p_value_from_report(is_report)

                # Purged K-Fold CV (panel-based, at least 3 folds)
                cv_result = None
                try:
                    factor_panel = factor_series.to_frame("f").copy()
                    fwd_panel = fwd.to_frame("r").copy()
                    cv_result = run_purged_kfold_cv(
                        factor_panel,
                        fwd_panel,
                        scoring_fn=scoring_fn_ic,
                        n_splits=min(cfg.n_purged_folds, 5),
                    )
                except Exception as cv_err:
                    logger.debug("Purged CV skipped for %s: %s", expr[:30], cv_err)

                passes = (
                    is_icir >= cfg.min_is_icir
                    and oos_icir >= cfg.min_oos_icir
                    and p_value < cfg.entry_p_value
                )
                base["is_report"] = is_report
                base["oos_report"] = oos_report
                base["cv_result"] = cv_result
                base["is_icir"] = is_icir
                base["oos_icir"] = oos_icir
                base["p_value"] = p_value
                base["passes_validation"] = bool(passes)
                if not passes:
                    base["fail_reason"] = (
                        f"IS_ICIR={is_icir:.3f}, OOS_ICIR={oos_icir:.3f}, p={p_value:.4f}"
                    )
                    logger.debug("Factor %s failed: %s", expr[:50], base["fail_reason"])
            except Exception as e:
                base["passes_validation"] = False
                base["fail_reason"] = str(e)
                logger.warning("Validation error for %s: %s", expr[:50], e)

            if base.get("passes_validation"):
                validated.append(base)

        # 任务级 purged-CV 摘要（缺算也写 UNKNOWN，禁止静默省略）
        cv_rows = [b for b in validated if b.get("cv_result") is not None]
        if cv_rows:
            means = []
            for b in cv_rows:
                cv = b["cv_result"]
                mean = getattr(cv, "mean_score", None)
                if mean is None and isinstance(cv, dict):
                    mean = cv.get("mean_score")
                if mean is not None:
                    means.append(float(mean))
            task.metadata["purged_cv"] = {
                "status": "ok",
                "n_factors": len(cv_rows),
                "n_folds": int(getattr(task.config, "n_purged_folds", 0) or 0),
                "mean_score": (sum(means) / len(means)) if means else None,
            }
        else:
            task.metadata["purged_cv"] = dict(_TRUST_UNKNOWN)
        return validated

    def _validate_factors_panel(
        self, task: MiningTask, factors: list[Any]
    ) -> list[dict]:
        """IS/OOS and purged CV using the same cross-sectional Rank IC scorer."""
        cfg = task.config
        close = task.panel.get("close") if isinstance(task.panel, dict) else None
        if not isinstance(close, pd.DataFrame) or not isinstance(
            task.forward_returns, pd.DataFrame
        ):
            raise TypeError(
                "Panel validation requires close and forward-return panels"
            )
        index = close.index
        assets = close.columns.intersection(task.forward_returns.columns)
        forward = task.forward_returns.reindex(index=index, columns=assets)
        n = len(index)
        split = int(n * 0.7)
        if split < 30 or n - split < 15 or len(assets) < 10:
            logger.warning("Insufficient panel samples for IS/OOS validation")
            return []

        lightgbm_evaluator = self._build_lightgbm_evaluator(
            task,
            index,
            assets,
            forward,
        )

        validated = []
        for result in factors:
            expr = result.expression
            base = {
                "expression": expr,
                "icir": result.icir,
                "stability": result.stability,
                "decay": result.decay,
                "turnover": result.turnover,
                "fitness": result.fitness,
                "validation_mode": "panel_rank_ic",
            }
            try:
                values = self._evaluate_expression_panel(
                    expr, task.panel, index, assets
                )
                if lightgbm_evaluator is not None:
                    candidate = self._panel_to_long(values, "candidate")
                    base["lightgbm_metrics"] = lightgbm_evaluator.evaluate(
                        candidate,
                        candidate_id=expr,
                    ).to_dict()
                is_report = self._panel_ic_report(
                    values.iloc[:split], forward.iloc[:split], expr
                )
                oos_report = self._panel_ic_report(
                    values.iloc[split:], forward.iloc[split:], expr
                )
                cv_result = run_purged_kfold_cv(
                    values,
                    forward,
                    scoring_fn=scoring_fn_ic,
                    n_splits=min(cfg.n_purged_folds, 5),
                )
                is_icir = float(is_report.icir or 0.0)
                oos_icir = float(oos_report.icir or 0.0)
                p_value = self._p_value_from_report(is_report)
                passes = (
                    is_icir >= cfg.min_is_icir
                    and oos_icir >= cfg.min_oos_icir
                    and p_value < cfg.entry_p_value
                )
                base.update(
                    {
                        "is_report": is_report,
                        "oos_report": oos_report,
                        "cv_result": cv_result,
                        "is_icir": is_icir,
                        "oos_icir": oos_icir,
                        "p_value": p_value,
                        "passes_validation": bool(passes),
                    }
                )
                if not passes:
                    base["fail_reason"] = (
                        f"IS_ICIR={is_icir:.3f}, OOS_ICIR={oos_icir:.3f}, "
                        f"p={p_value:.4f}"
                    )
            except Exception as exc:
                base["passes_validation"] = False
                base["fail_reason"] = str(exc)
                logger.warning("Panel validation error for %s: %s", expr[:50], exc)
            if base.get("passes_validation"):
                validated.append(base)

        if lightgbm_evaluator is not None:
            records = lightgbm_evaluator.trial_records_
            task.metadata["lightgbm_oof_increment"] = {
                "status": "ok",
                "trial_family": "lightgbm_oof_increment",
                "n_trials": len(records),
            }
            ledger = dict(task.metadata.get("trial_ledger") or {})
            base_trials = int(
                ledger.get(
                    "search_n_trials",
                    ledger.get("n_trials", 0),
                )
                or 0
            )
            ledger["search_n_trials"] = base_trials
            ledger["n_trials"] = base_trials + len(records)
            task.metadata["trial_ledger"] = ledger

        cv_rows = [item for item in validated if item.get("cv_result") is not None]
        if cv_rows:
            means = [float(item["cv_result"].mean_ic) for item in cv_rows]
            task.metadata["purged_cv"] = {
                "status": "ok",
                "n_factors": len(cv_rows),
                "n_folds": int(cfg.n_purged_folds),
                "mean_score": sum(means) / len(means),
            }
        else:
            task.metadata["purged_cv"] = dict(_TRUST_UNKNOWN)
        return validated

    @staticmethod
    def _panel_to_long(frame: pd.DataFrame, name: str) -> pd.Series:
        index = pd.MultiIndex.from_product(
            [frame.index, frame.columns],
            names=["date", "symbol"],
        )
        return pd.Series(
            frame.to_numpy(dtype=float).ravel(),
            index=index,
            name=name,
        )

    def _build_lightgbm_evaluator(self, task, index, assets, forward):
        if not task.config.use_lightgbm_evaluator:
            return None
        from quant.factors.mining.gp_v2.evaluation.lightgbm_evaluator import (
            LightGBMEvaluator,
        )

        baseline = task.lightgbm_oof_predictions
        if baseline is None:
            raise ValueError("explicit LightGBM OOF predictions are required")
        if isinstance(baseline, pd.DataFrame):
            baseline = self._panel_to_long(
                baseline.reindex(index=index, columns=assets),
                "lightgbm_oof",
            )
        if not isinstance(baseline, pd.Series):
            raise TypeError("LightGBM OOF predictions must be a Series or DataFrame")
        returns = self._panel_to_long(forward, "forward_returns")
        return LightGBMEvaluator(
            baseline,
            returns,
            development_end=index.max(),
            baseline_is_oof=True,
            candidate_weight=task.config.lightgbm_candidate_weight,
        )

    def _apply_multiple_testing_correction(
        self, task: MiningTask, factors: list[dict]
    ) -> list[dict]:
        """Apply correction over the declared full trial family, not top-K."""
        cfg = task.config
        method = (cfg.correction_method or "none").lower()
        ledger = task.metadata.get("trial_ledger") or {}
        family = str(ledger.get("trial_family", "auto_mining"))
        n_trials = max(len(factors), int(ledger.get("n_trials", 0) or 0))
        if method == "none":
            for factor in factors:
                factor["correction_passed"] = True
            task.metadata["correction"] = {
                "method": "none",
                "n_tests": n_trials,
                "trial_family": family,
            }
            return factors
        if not factors:
            task.metadata["correction"] = {
                "method": method,
                "n_tests": n_trials,
                "trial_family": family,
                "n_survived": 0,
            }
            return factors

        observed = np.array(
            [
                float(f["p_value"]) if f.get("p_value") is not None else 1.0
                for f in factors
            ],
            dtype=float,
        )
        # Unreturned hypotheses carry no validated p-value; p=1 is conservative
        # and, crucially, keeps them in the declared correction family.
        pvals = np.pad(observed, (0, n_trials - len(observed)), constant_values=1.0)
        try:
            from quant.factors.mining.gp_v2.statistics import (
                CorrectionMethod,
                MultipleTestingCorrector,
            )

            corrector = MultipleTestingCorrector(alpha=cfg.correction_alpha)
            result = corrector.correct(pvals, CorrectionMethod(method))
        except Exception as e:
            logger.warning("multiple-testing correction failed (%s): %s", method, e)
            for factor in factors:
                factor["correction_passed"] = False
            task.metadata["correction"] = {
                "method": method,
                "error": str(e),
                "n_tests": n_trials,
                "trial_family": family,
            }
            return factors

        adjusted = np.asarray(result.adjusted_pvalues, dtype=float)
        rejected = np.asarray(result.rejected, dtype=bool)
        for f, adj, ok in zip(
            factors, adjusted[: len(factors)], rejected[: len(factors)], strict=False
        ):
            f["p_value_raw"] = f.get("p_value")
            f["p_value"] = float(adj)
            f["correction_passed"] = bool(ok)

        survivors = [f for f in factors if f.get("correction_passed")]
        task.metadata["correction"] = {
            "method": method,
            "alpha": cfg.correction_alpha,
            "n_tests": int(result.n_tests),
            "n_survived": int(result.n_rejected),
            "dropped": bool(cfg.drop_failed_correction),
            "trial_family": family,
        }
        logger.info(
            "Multiple-testing (%s): %d/%d survived alpha=%.3f",
            method,
            int(result.n_rejected),
            int(result.n_tests),
            cfg.correction_alpha,
        )
        if cfg.drop_failed_correction:
            return survivors
        return factors

    def _production_candidates(
        self, task: MiningTask, factors: list[dict]
    ) -> list[dict]:
        """Fail closed: research candidates are not automatically producible."""
        method = (task.config.correction_method or "none").lower()
        return [
            factor
            for factor in factors
            if factor.get("passes_validation", True)
            and (method == "none" or factor.get("correction_passed") is True)
        ]

    @staticmethod
    def _select_extended_targets(factors: list[dict], top_n: int) -> set | None:
        """Expressions allowed to pay for extended metrics; None means "all"."""
        if top_n <= 0:
            return None
        ranked = sorted(
            (cand for cand in factors if cand.get("passes_validation")),
            key=_core_rank_key,
            reverse=True,
        )
        return {cand["expression"] for cand in ranked[:top_n]}

    def _build_crowding_panel(
        self, factors: list[dict], factor_data: dict, targets: set | None
    ) -> pd.DataFrame | None:
        """Columns are the mean-series of the peers that get extended metrics."""
        series_map = {}
        for cand in factors:
            if not cand.get("passes_validation"):
                continue
            cexpr = cand["expression"]
            if targets is not None and cexpr not in targets:
                continue
            s = self._series_for(cexpr, factor_data)
            if s is not None:
                series_map[cexpr[:32]] = s
        return pd.DataFrame(series_map) if len(series_map) >= 2 else None

    @staticmethod
    def _apply_extended_metrics(metrics: FactorMetrics, ext: dict) -> None:
        """Copy whichever extended metrics were actually computed."""
        if ext.get("tiered_returns"):
            metrics.tiered_returns = ext["tiered_returns"]
        for attr, key in _EXTENDED_FIELD_MAP:
            value = ext.get(key)
            if value is not None:
                setattr(metrics, attr, value)

    @staticmethod
    def _beta_neutral_metrics(factor_panel, fwd_panel, beta_cache, expr) -> dict:
        """β 中性化指标（best-effort，失败返回空字典）。"""
        try:
            from quant.factors.mining.gp_v2.extended_eval import (
                compute_beta_neutral_ic,
            )

            bn = compute_beta_neutral_ic(factor_panel, fwd_panel, beta_cache=beta_cache)
        except Exception as e:
            logger.debug("beta-neutral IC failed for %s: %s", expr[:30], e)
            return {}
        if bn is None:
            return {}
        return {
            "beta_neutral_ic": float(getattr(bn, "neutral_icir", 0.0) or 0.0),
            "beta": float(getattr(bn, "avg_beta", 0.0) or 0.0),
        }

    def _score_and_grade(
        self, task: MiningTask, factors: list[dict[str, Any]]
    ) -> list[FactorRecord]:
        records = []
        close_series = self._get_close_series(task.panel)
        factor_data = self._get_factor_data(task.panel, close_series.index)
        self._get_target_series(task.forward_returns, close_series.index)

        # Batch crowding panel: columns are the mean-series of every candidate,
        # so crowding can be measured against peers in the same run.
        crowding_panel = None
        extended_exprs: set[str] | None = None
        beta_cache = None
        if task.config.extended_metrics:
            top_n = int(getattr(task.config, "extended_metrics_top_n", 0) or 0)
            extended_exprs = self._select_extended_targets(factors, top_n)
            crowding_panel = self._build_crowding_panel(
                factors, factor_data, extended_exprs
            )
            # 滚动 β 只依赖收益面板：整批因子共用一份，避免每个因子重算
            # （300x100 面板实测 0.081 s/因子，见 docs/audit/FACTOR_PERF_BENCHMARK.md）。
            try:
                from quant.factors.mining.gp_v2.extended_eval import (
                    rolling_beta_panel,
                )

                beta_cache = rolling_beta_panel(task.forward_returns)
            except Exception as e:
                logger.debug("rolling beta precompute unavailable: %s", e)
                beta_cache = None

        for f in factors:
            if not f.get("passes_validation"):
                continue
            expr = f["expression"]
            is_report = f["is_report"]
            try:
                factor_values = evaluate_lisp_expression(
                    expr,
                    {k: np.asarray(v, dtype=float) for k, v in factor_data.items()},
                )
                factor_series = pd.Series(
                    factor_values, index=close_series.index, name=expr
                )
            except Exception as e:
                logger.warning("Scoring skipped for %s: %s", expr[:50], e)
                continue

            metrics = FactorMetrics(
                ic_mean=is_report.ic_mean or 0.0,
                ic_std=is_report.ic_std or 0.0,
                icir=is_report.icir or 0.0,
                t_stat=is_report.t_stat or 0.0,
                p_value=f.get("p_value", 1.0),
                stability=f.get("stability", 0.0),
                decay_auc=f.get("decay", 0.0),
                turnover=f.get("turnover", 1.0),
                n_samples=len(factor_series.dropna()),
            )

            # Extended metrics (best-effort; missing values stay at defaults)
            if task.config.extended_metrics and (
                extended_exprs is None or expr in extended_exprs
            ):
                ext = self._compute_extended_metrics(
                    expr,
                    task.panel,
                    task.forward_returns,
                    close_series.index,
                    crowding_panel=crowding_panel,
                    factor_name=expr[:32],
                    beta_cache=beta_cache,
                )
                self._apply_extended_metrics(metrics, ext)

            metrics.composite_score = self._composite_score(
                metrics, oos_icir=f.get("oos_icir", 0.0)
            )
            metrics.grade = self._letter_grade(metrics)

            # Generate runnable code + LaTeX so the library can show both
            generated = generate_factor_code(
                expr, func_name="factor_" + _safe_name(expr)
            )
            trust = ensure_trust_metadata(task.metadata)
            cv = f.get("cv_result")
            factor_purged: dict[str, Any] = {
                "status": "ok" if cv is not None else "UNKNOWN",
            }
            if cv is not None:
                mean = getattr(cv, "mean_score", None)
                if mean is None and isinstance(cv, dict):
                    mean = cv.get("mean_score")
                if mean is not None:
                    factor_purged["mean_score"] = float(mean)
            record = FactorRecord(
                name="auto_" + expr[:30],
                formula=FactorFormula(
                    expression=expr,
                    code=generated.get("code", ""),
                    latex=generated.get("latex", ""),
                ),
                params=FactorParams(
                    template_name="gp_v2",
                    raw_params={
                        "purged_cv": factor_purged,
                        "multiple_testing": trust.get("multiple_testing"),
                        "lightgbm": f.get("lightgbm_metrics"),
                    },
                ),
                lineage=FactorLineage(
                    source="gp_v2",
                    generation=0,
                    search_id=task.task_id,
                    discovery_time=datetime.now(),
                ),
                category=self._infer_category(expr),
                metrics=metrics,
                validation_count=1,
                last_validated=datetime.now(),
                notes=self._correction_note(task, f),
            )
            record.update_status()
            records.append(record)
        return records

    @staticmethod
    def _correction_note(task: MiningTask, f: dict[str, Any]) -> str:
        """Traceability note for the multiple-testing correction."""
        meta = (task.metadata or {}).get("correction") or {}
        if not meta or meta.get("method") in (None, "none"):
            return ""
        raw = f.get("p_value_raw")
        adj = f.get("p_value")
        passed = f.get("correction_passed")
        parts = ["correction={}".format(meta.get("method"))]
        if raw is not None:
            parts.append(f"p_raw={float(raw):.4g}")
        if adj is not None:
            parts.append(f"p_adj={float(adj):.4g}")
        if passed is not None:
            parts.append(f"passed={bool(passed)}")
        return ", ".join(parts)

    def _series_for(self, expr: str, factor_data: dict) -> pd.Series | None:
        """Compute a factor's value series, or None on failure."""
        try:
            vals = evaluate_lisp_expression(
                expr, {k: np.asarray(v, dtype=float) for k, v in factor_data.items()}
            )
            idx = None
            for v in factor_data.values():
                idx = pd.Series(v).index
                break
            return pd.Series(np.asarray(vals, dtype=float), index=idx, name=expr)
        except Exception as e:
            logger.debug("Series eval failed for %s: %s", expr[:40], e)
            return None

    def _dedup_factors(
        self, task: MiningTask, records: list[FactorRecord]
    ) -> list[FactorRecord]:
        """Drop candidates that are highly correlated with better factors.

        The comparison pool contains both the current batch (higher score
        wins) and the already-stored library factors.
        """
        cfg = task.config
        close_series = self._get_close_series(task.panel)
        factor_data = self._get_factor_data(task.panel, close_series.index)

        # Candidate factor values keyed by factor_id
        cand_values: dict[str, pd.Series] = {}
        cand_scores: dict[str, float] = {}
        by_id: dict[str, FactorRecord] = {}
        for rec in records:
            s = self._series_for(rec.formula.expression, factor_data)
            if s is None:
                continue
            cand_values[rec.factor_id] = s
            cand_scores[rec.factor_id] = rec.metrics.composite_score
            by_id[rec.factor_id] = rec

        if not cand_values:
            return records

        # Existing library factors as incumbents
        incumbent_values: dict[str, pd.Series] = {}
        incumbent_scores: dict[str, float] = {}
        try:
            existing = self.storage.list_factors(limit=500)
        except Exception:
            existing = []
        for rec in existing:
            if rec.factor_id in cand_values:
                continue
            s = self._series_for(rec.formula.expression, factor_data)
            if s is None:
                continue
            incumbent_values[rec.factor_id] = s
            incumbent_scores[rec.factor_id] = rec.metrics.composite_score

        flt = FactorCorrelationFilter(
            threshold=cfg.dedup_threshold, method=cfg.dedup_method
        )
        result = flt.select_representatives(
            cand_values,
            cand_scores,
            incumbent_values=incumbent_values,
            incumbent_scores=incumbent_scores,
        )

        logger.info(
            "Dedup kept %d, dropped %d (of %d candidates)",
            len(result.kept),
            len(result.dropped),
            len(cand_values),
        )
        task.metadata["dedup"] = {
            "kept": len(result.kept),
            "dropped": len(result.dropped),
            "threshold": cfg.dedup_threshold,
        }
        return [by_id[k] for k in result.kept if k in by_id]

    def _infer_category(self, expr: str) -> FactorCategory:
        e = expr.lower()
        if any(k in e for k in ["ts_mean", "ts_rank", "ts_zscore"]):
            return FactorCategory.MOMENTUM
        if any(k in e for k in ["ts_std", "vol"]):
            return FactorCategory.VOLATILITY
        if any(k in e for k in ["volume", "turnover"]):
            return FactorCategory.VOLUME_PRICE
        if any(k in e for k in ["ts_delta", "reversal"]):
            return FactorCategory.REVERSAL
        return FactorCategory.OTHER

    @staticmethod
    def _composite_score(metrics: FactorMetrics, oos_icir: float = 0.0) -> float:
        """Blend key factor-quality dimensions into one 0-1 score.

        Weights (sum = 1.0):
            |ICIR|   0.40
            stability 0.25
            decay     0.20
            OOS ICIR  0.10
            turnover (low is better) 0.05
        """
        abs_icir = min(abs(metrics.icir) / 0.8, 1.0)
        stability = max(0.0, min(metrics.stability, 1.0))
        decay = max(0.0, min(metrics.decay_auc, 1.0))
        oos = min(max(abs(oos_icir) / 0.5, 0.0), 1.0)
        turnover_fit = max(0.0, min(1.0 - metrics.turnover, 1.0))
        return round(
            0.40 * abs_icir
            + 0.25 * stability
            + 0.20 * decay
            + 0.10 * oos
            + 0.05 * turnover_fit,
            4,
        )

    @staticmethod
    def _letter_grade(metrics: FactorMetrics) -> str:
        """Map metrics to a letter grade A/B/C/D/F."""
        icir = abs(metrics.icir)
        stab = metrics.stability
        p = metrics.p_value
        if icir >= 0.5 and stab >= 0.7 and p < 0.01:
            return "A"
        if icir >= 0.3 and stab >= 0.5 and p < 0.05:
            return "B"
        if icir >= 0.15 and p < 0.1:
            return "C"
        if icir >= 0.05:
            return "D"
        return "F"

    def _store_factors(
        self, task: MiningTask, records: list[FactorRecord]
    ) -> list[str]:
        stored = []
        for record in records:
            if self.storage.exists(record.factor_id):
                existing = self.storage.get(record.factor_id)
                fingerprint = self._development_fingerprint(task)
                if fingerprint and existing is not None:
                    self.storage.append_validation(
                        existing,
                        record.metrics,
                        context="mining_validation_" + task.task_id,
                        data_fingerprint=fingerprint,
                        provenance={
                            "task_id": task.task_id,
                            "validation_mode": (
                                "panel_rank_ic"
                                if task.config.use_panel_ic
                                else "legacy_series_ic"
                            ),
                            "forward_days": task.config.forward_days,
                        },
                    )
                else:
                    if existing is None:
                        logger.warning(
                            "Skipped metric-history append for %s: factor not found",
                            record.factor_id,
                        )
                    else:
                        logger.warning(
                            "Skipped metric-history append for %s: task has no "
                            "development panel fingerprint",
                            record.factor_id,
                        )
            else:
                self.storage.save(record)
            stored.append(record.factor_id)
        return stored

    def _save_task_record(self, task: MiningTask) -> None:
        task.metadata = ensure_trust_metadata(task.metadata)
        task_file = Path(self.config.results_dir) / ("task_" + task.task_id + ".json")
        with task_file.open("w", encoding="utf-8") as f:
            json.dump(task.to_dict(), f, indent=2, ensure_ascii=False)

    def get_task(self, task_id: str) -> MiningTask | None:
        with self._task_lock:
            return self._tasks.get(task_id)

    def list_tasks(self) -> list[dict]:
        with self._task_lock:
            return [t.to_dict() for t in self._tasks.values()]

    def revalidate_factors(
        self,
        days: int | None = None,
        panel: Any = None,
        forward_returns: Any = None,
    ) -> dict[str, Any]:
        """Revalidate from explicit fresh panels; never copy cached metrics."""
        report = self.run_maintenance(
            panel=panel,
            forward_returns=forward_returns,
            days=days,
        )
        return report.to_dict()  # type: ignore[attr-defined]

    def get_strong_factors(self, limit: int = 20) -> list[FactorRecord]:
        return self.storage.get_strong_factors(limit)

    def get_failed_factors(self, limit: int = 20) -> list[FactorRecord]:
        return self.storage.get_failed_factors(limit)

    def get_decayed_factors(self, limit: int = 20) -> list[FactorRecord]:
        return self.storage.get_decayed_factors(limit)

    def get_library_stats(self) -> dict[str, Any]:
        return self.storage.get_statistics()

    def get_reporter(self) -> "FactorReporter":
        """Return a FactorReporter bound to this pipeline's storage."""
        from .reporting import FactorReporter

        return FactorReporter(self.storage)

    def get_scheduler(self, config=None) -> "FactorMaintenanceScheduler":
        """Return a maintenance scheduler bound to this pipeline's storage."""
        from .scheduler import FactorMaintenanceScheduler, RevalidationConfig

        if config is None:
            config = RevalidationConfig(
                interval_days=self.config.revalidate_interval_days,
                forward_days=self.config.forward_days,
            )
        return FactorMaintenanceScheduler(self.storage, config)

    def run_maintenance(self, panel=None, forward_returns=None, days=None, force=False) -> dict[str, Any]:
        """Run one revalidation cycle against explicit fresh panel data."""
        scheduler = self.get_scheduler()
        return scheduler.run_cycle(panel, forward_returns, force=force, days=days)

    def report_markdown(self, **kwargs: Any) -> str:
        return self.get_reporter().to_markdown(**kwargs)

    def report_html(self, **kwargs: Any) -> str:
        return self.get_reporter().to_html(**kwargs)

    def export_factors(
        self, status: FactorStatus | None = None, format: str = "dataframe"
    ) -> pd.DataFrame | str:
        factors = self.storage.list_factors(status=status, limit=10000)
        data = [f.get_summary() for f in factors]
        df = pd.DataFrame(data)
        if format == "csv":
            return df.to_csv(index=False)
        if format == "json":
            return df.to_json(orient="records", force_ascii=False)
        return df

    def close(self) -> None:
        self.storage.close()
        if self._executor:
            self._executor.shutdown(wait=True)

    def __enter__(self) -> "AutoMiningPipeline":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def run_auto_mining(
    panel: Any, forward_returns: Any, config: MiningConfig | None = None, async_mode: bool = False
) -> MiningTask:
    """Convenience wrapper for automated mining"""
    pipeline = AutoMiningPipeline(config)
    task = pipeline.create_task(panel, forward_returns, config)
    return pipeline.run_task(task.task_id, async_mode)


__all__ = [
    "MiningConfig",
    "MiningTask",
    "AutoMiningPipeline",
    "run_auto_mining",
    "ensure_trust_metadata",
]
