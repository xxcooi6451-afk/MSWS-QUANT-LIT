"""Automatic factor mining, diagnostics, ranking, and persistence.

Engine status
-------------
This module is the **legacy** mining engine (candidate-operator enumeration).
It remains the default behind ``POST /api/factors/mine`` and is still fully
supported, but new work should prefer the GP v2.0 engine:

* ``POST /api/factors/mine`` with ``engine=gp_v2`` routes to
  :class:`quant.factors.mining.factor_library.AutoMiningPipeline`
* Factors written here are mirrored into the factor library via
  ``factor_library_adapter.mirror_factor`` (see ``VIBE_FACTOR_LIBRARY_DUAL_WRITE``)

Keep this module until the ``gp_v2`` engine is confirmed to cover all of its
options (preprocessing / holding periods / rolling window / DSL expressions).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.common.reproducibility import TrialLedger
from quant.data.factor_store import store_factor
from quant.factors.mining.cancellation import MiningCancelled
from quant.factors.mining.diagnostics import (
    FactorDiagnostics,
    evaluate_factor_diagnostics,
)
from quant.factors.mining.dsl.parser import (
    compile_expression,
)
from quant.factors.mining.operators import OPERATORS, OperatorSpec
from quant.factors_zoo.evaluation import (
    compute_ic_analysis,
)

# Import extended metrics for persistence
try:
    from quant.factors.mining.extended_metrics import (
        analyze_crowding_overlap,
        analyze_quantile_returns,
        analyze_stability_robustness,
        analyze_turnover_capacity,
        generate_factor_scorecard,
    )
except ImportError:
    analyze_quantile_returns = None
    analyze_turnover_capacity = None
    analyze_crowding_overlap = None
    analyze_stability_robustness = None
    generate_factor_scorecard = None
from quant.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

_FORMULAS: dict[str, str] = {
    "momentum": "close_t / close_{t-{n}} - 1",
    "mean_reversion": (
        "(close_t - rolling_mean(close, {n})) / rolling_std(close, {n})"
    ),
    "volatility": "rolling_std(pct_change(close, 1), {n})",
    "vp_corr": "rolling_corr(close, volume, {n})",
    "ts_score": (
        "(close_t - rolling_min(close, {n})) / "
        "(rolling_max(close, {n}) - rolling_min(close, {n}))"
    ),
    "reversal": "-pct_change(close, {n})",
}

_PREPROCESSING_RECIPES = {
    "none",
    "raw",
    "winsorize",
    "standardize",
    "winsorize+standardize",
}


def build_candidate_operators(*, window_step: int = 5) -> list[OperatorSpec]:
    """Expand registered operator families into bounded window variants."""
    if not 1 <= window_step <= 20:
        raise ConfigurationError("window_step must be between 1 and 20")

    candidates: list[OperatorSpec] = []
    for operator in OPERATORS:
        start, end = operator.n_range
        windows = set(range(start, end + 1, window_step))
        windows.add(operator.default_n)
        candidates.extend(
            replace(
                operator,
                name=f"{operator.name}_{window}",
                default_n=window,
            )
            for window in sorted(windows)
        )
    return candidates


def build_dsl_candidates(
    dsl_expressions: list[str],
    *,
    panel: dict[str, pd.DataFrame],
    preprocessing: str = "winsorize+standardize",
) -> list[OperatorSpec]:
    """Build operator candidates from DSL expressions."""
    from quant.factors.mining.operators import OperatorSpec

    del panel, preprocessing
    candidates: list[OperatorSpec] = []
    for i, expr in enumerate(dsl_expressions):
        try:
            compiled = compile_expression(expr)
            name = f"dsl_{i}"
            need_vol = "volume" in expr.lower()

            def make_apply(compiled_expr: Any) -> Any:
                def apply(
                    close: pd.DataFrame, volume: pd.DataFrame | None = None
                ) -> pd.DataFrame:
                    data = {"close": close}
                    if volume is not None:
                        data["volume"] = volume
                    return compiled_expr(data)

                return apply

            op = OperatorSpec(
                name=name,
                family="dsl",
                n_range=(1, 1),
                default_n=1,
                need_volume=need_vol,
                panel_apply=make_apply(compiled),
                metadata={"rendered_expression": expr},
            )
            candidates.append(op)
        except Exception as e:
            logger.warning("Failed to compile DSL expression '%s': %s", expr, e)
            continue
    return candidates


def _effectiveness(diagnostics: FactorDiagnostics) -> str:
    if diagnostics.validation_status != "ok" or diagnostics.n_periods == 0:
        return "invalid"
    if diagnostics.composite_score >= 65.0:
        return "strong"
    if diagnostics.composite_score >= 35.0:
        return "watch"
    return "invalid"


def _formula(operator: OperatorSpec) -> str:
    rendered = (operator.metadata or {}).get("rendered_expression")
    if rendered is not None:
        return str(rendered)
    key = operator.name.rsplit("_", 1)[0]
    template = _FORMULAS.get(key)
    if template is None:
        return str(operator.name)
    # 模板占位符为 {n}；不要用裸 replace("n", ...)，否则会破坏
    # rolling/pct_change 等单词中的字母 n（历史事故：pct_change → pct_cha20ge）。
    return template.replace("{n}", str(operator.default_n))


def _code(operator: OperatorSpec) -> str:
    rendered = (operator.metadata or {}).get("rendered_expression")
    if rendered:
        return (
            "from quant.factors.mining.dsl.parser import compile_expression\n\n"
            "def compute(panel):\n"
            f"    fn = compile_expression({rendered!r})\n"
            "    return fn({'close': panel['close'], "
            "'volume': panel.get('volume')})\n"
        )
    function_name = operator.name.rsplit("_", 1)[0]
    if operator.need_volume:
        return (
            "from quant.factors.mining.operators import vp_corr\n\n"
            "def compute(panel):\n"
            f"    return vp_corr(panel['close'], panel['volume'], "
            f"n={operator.default_n})\n"
        )
    return (
        f"from quant.factors.mining.operators import {function_name}\n\n"
        "def compute(panel):\n"
        f"    return {function_name}(panel['close'], "
        f"n={operator.default_n})\n"
    )


def _rank_correlation(
    left: pd.DataFrame, right: pd.DataFrame, index: pd.Index
) -> float:
    common = left.index.intersection(right.index).intersection(index)
    if len(common) < 3:
        return 0.0
    left_ranks = left.loc[common].rank(axis=1, pct=True)
    right_ranks = right.loc[common].rank(axis=1, pct=True)
    left_values = left_ranks.to_numpy().ravel()
    right_values = right_ranks.to_numpy().ravel()
    valid = ~(pd.isna(left_values) | pd.isna(right_values))
    if valid.sum() < 3:
        return 0.0
    correlation = pd.Series(left_values[valid]).corr(
        pd.Series(right_values[valid]), method="spearman"
    )
    if pd.isna(correlation):
        return 0.0
    return float(abs(correlation))


def _evaluate_candidates(
    candidates: list[OperatorSpec],
    panel: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    *,
    validation_ratio: float,
    preprocessing: str,
    trial_ledger: TrialLedger | None = None,
) -> list[tuple[OperatorSpec, FactorDiagnostics, pd.DataFrame]]:
    close = panel.get("close")
    volume = panel.get("volume")
    if not isinstance(close, pd.DataFrame) or close.empty:
        return []
    if not isinstance(forward_returns, pd.DataFrame) or forward_returns.empty:
        return []

    evaluated: list[tuple[OperatorSpec, FactorDiagnostics, pd.DataFrame]] = []
    for operator in candidates:
        if operator.need_volume and not isinstance(volume, pd.DataFrame):
            continue
        try:
            factor = operator.apply(close, volume)
            if not isinstance(factor, pd.DataFrame):
                continue
            factor = _preprocess_factor_panel(factor, preprocessing)
            factor.name = operator.name
            diagnostics = evaluate_factor_diagnostics(
                factor,
                forward_returns,
                validation_ratio=validation_ratio,
            )
            diagnostics = replace(diagnostics, factor_name=operator.name)
            evaluated.append((operator, diagnostics, factor))
            if trial_ledger is not None:
                trial_ledger.record(
                    operator.name,
                    {
                        "window": operator.default_n,
                        "validation_ratio": validation_ratio,
                        "preprocessing": preprocessing,
                    },
                    source="greedy",
                    p_value=diagnostics.p_value,
                    status=diagnostics.validation_status,
                )
        except Exception:
            if trial_ledger is not None:
                trial_ledger.record(
                    operator.name,
                    {
                        "window": operator.default_n,
                        "validation_ratio": validation_ratio,
                        "preprocessing": preprocessing,
                    },
                    source="greedy",
                    status="error",
                )
            continue
    return evaluated


def _ranked_evaluated(
    evaluated: list[tuple[OperatorSpec, FactorDiagnostics, pd.DataFrame]],
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for rank, (operator, diagnostics, _) in enumerate(evaluated, 1):
        metrics = diagnostics.to_dict()
        ranked.append(
            {
                "rank": rank,
                "id": f"generated/{operator.name}",
                "name": operator.name,
                "category": "generated",
                "formula": _formula(operator),
                "score": diagnostics.composite_score,
                "effectiveness": _effectiveness(diagnostics),
                "validation_status": diagnostics.validation_status,
                "metrics": metrics,
                "generated": True,
            }
        )
    return ranked


def _validate_mining_options(
    *,
    max_factors: int,
    min_icir: float,
    max_pair_corr: float,
    validation_ratio: float,
) -> None:
    if not 1 <= max_factors <= 20:
        raise ConfigurationError("max_factors must be between 1 and 20")
    if not 0.05 <= min_icir <= 1.0:
        raise ConfigurationError("min_icir must be between 0.05 and 1.0")
    if not 0.1 <= max_pair_corr <= 1.0:
        raise ConfigurationError("max_pair_corr must be between 0.1 and 1.0")
    if not 0.1 <= validation_ratio <= 0.5:
        raise ConfigurationError("validation_ratio must be between 0.1 and 0.5")


def _validate_rolling_window(rolling_window: int) -> None:
    if not 10 <= rolling_window <= 1000:
        raise ConfigurationError("rolling_window must be between 10 and 1000")


def _validate_preprocessing(preprocessing: str) -> None:
    if preprocessing not in _PREPROCESSING_RECIPES:
        raise ConfigurationError(
            "preprocessing must be one of: " + ", ".join(sorted(_PREPROCESSING_RECIPES))
        )


def _validate_holding_periods(holding_periods: tuple[int, ...]) -> None:
    if not holding_periods:
        raise ConfigurationError("holding_periods must not be empty")
    if any(not 1 <= period <= 120 for period in holding_periods):
        raise ConfigurationError("holding_periods must be between 1 and 120")


def _preprocess_factor_panel(factor: pd.DataFrame, preprocessing: str) -> pd.DataFrame:
    if preprocessing in ("none", "raw"):
        return factor.copy()

    processed = factor.copy()
    for step in preprocessing.split("+"):
        if step == "winsorize":
            means = processed.mean(axis=1)
            stds = processed.std(axis=1)
            lower = means - 3.0 * stds
            upper = means + 3.0 * stds
            processed = processed.clip(lower=lower, upper=upper, axis=0)
        elif step == "standardize":
            means = processed.mean(axis=1)
            stds = processed.std(axis=1)
            processed = processed.sub(means, axis=0)
            safe_stds = stds.replace(0.0, np.nan)
            processed = processed.div(safe_stds, axis=0).fillna(0.0)
        else:
            raise ConfigurationError(f"unknown preprocessing step: {step}")
    return processed


def _is_too_correlated(
    factor: pd.DataFrame,
    selected: list[tuple[OperatorSpec, FactorDiagnostics, pd.DataFrame]],
    index: pd.Index,
    max_pair_corr: float,
) -> bool:
    return any(
        _rank_correlation(factor, selected_factor, index) >= max_pair_corr
        for _, _, selected_factor in selected
    )


def _select_factors(
    evaluated: list[tuple[OperatorSpec, FactorDiagnostics, pd.DataFrame]],
    *,
    max_factors: int,
    min_icir: float,
    max_pair_corr: float,
    index: pd.Index,
) -> tuple[list[tuple[OperatorSpec, FactorDiagnostics, pd.DataFrame]], set[str]]:
    selected: list[tuple[OperatorSpec, FactorDiagnostics, pd.DataFrame]] = []
    selected_names: set[str] = set()
    for operator, diagnostics, factor in evaluated:
        if len(selected) >= max_factors:
            break
        if diagnostics.validation_status != "ok":
            continue
        if abs(diagnostics.validation_icir) < min_icir:
            continue
        if _is_too_correlated(factor, selected, index, max_pair_corr):
            continue
        selected.append((operator, diagnostics, factor))
        selected_names.add(operator.name)
    return selected, selected_names


def _factor_meta(
    operator: OperatorSpec,
    diagnostics: FactorDiagnostics,
    effectiveness: str,
) -> tuple[dict[str, object], dict[str, object]]:
    metrics = diagnostics.to_dict()
    meta: dict[str, object] = {
        "class_": operator.family,
        "prep": "raw",
        "generated": True,
        "operator": operator.name,
        "family": operator.family,
        "window": operator.default_n,
        "formula": _formula(operator),
        "code": _code(operator),
        "metrics": metrics,
        "score": diagnostics.composite_score,
        "effectiveness": effectiveness,
    }
    return meta, metrics


def _save_selected_factors(
    selected: list[tuple[OperatorSpec, FactorDiagnostics, pd.DataFrame]],
    *,
    price_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    volume_panel: pd.DataFrame | None,
    peer_factors: dict[str, pd.DataFrame] | None,
    holding_periods: tuple[int, ...],
    preprocessing: str,
    rolling_window: int,
    root: Path | str | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    saved: list[dict[str, Any]] = []
    counts = {"strong": 0, "watch": 0, "invalid": 0}
    for operator, diagnostics, factor in selected:
        effectiveness = _effectiveness(diagnostics)
        counts[effectiveness] += 1
        meta, metrics = _factor_meta(operator, diagnostics, effectiveness)
        ic_analysis = compute_ic_analysis(
            factor,
            price_panel,
            factor_name=operator.name,
            holding_periods=holding_periods,
            rolling_window=rolling_window,
        )
        # Serialize ICAnalysis for persistence
        ic_analysis_payload = {
            "factor_name": ic_analysis.factor_name,
            "results": [
                {
                    "holding_period": r.holding_period,
                    "ic_values": r.ic_series,
                    "ic_mean": r.ic_mean,
                    "ic_std": r.ic_std,
                    "icir": r.icir,
                    "information_ratio_annualized": r.information_ratio_annualized,
                    "ic_positive_ratio": r.ic_positive_ratio,
                    "t_stat": r.t_stat,
                    "p_value": r.p_value,
                    "confidence_interval_95": r.confidence_interval_95,
                    "is_significant": r.is_significant,
                    "rolling_ic_mean": r.rolling_ic_mean,
                    "rolling_ic_std": r.rolling_ic_std,
                    "sample_count": r.sample_count,
                }
                for r in ic_analysis.results
            ],
            "best_period": ic_analysis.best_period,
            "half_life_days": ic_analysis.half_life_days,
            "overall_significant": ic_analysis.overall_significant,
            "summary_table": ic_analysis.summary_table,
        }
        # Create decay_payload for backward compatibility
        decay_payload = {
            "periods": [r.holding_period for r in ic_analysis.results],
            "ic_values": [r.ic_mean for r in ic_analysis.results],
            "peak_ic": max((r.ic_mean for r in ic_analysis.results), default=0.0),
            "peak_period": ic_analysis.best_period,
            "half_life_days": ic_analysis.half_life_days,
        }
        meta["prep"] = preprocessing
        meta["preprocessing"] = preprocessing
        meta["ic_analysis"] = ic_analysis_payload
        meta["decay"] = decay_payload

        # Extended metrics (quantile, turnover, crowding, stability, scorecard)
        extended_payload = {}
        if analyze_quantile_returns is not None:
            try:
                qr = analyze_quantile_returns(factor, forward_returns, n_quantiles=10)
                extended_payload["quantile"] = qr.to_dict()
            except Exception:
                pass
        if (
            analyze_turnover_capacity is not None
            and volume_panel is not None
            and price_panel is not None
        ):
            try:
                tr = analyze_turnover_capacity(
                    factor, volume_panel, price_panel, n_quantiles=5
                )
                extended_payload["turnover"] = tr.to_dict()
            except Exception:
                pass
        if analyze_crowding_overlap is not None and peer_factors:
            try:
                cr = analyze_crowding_overlap(factor, peer_factors)
                extended_payload["crowding"] = cr.to_dict()
            except Exception:
                pass
        if analyze_stability_robustness is not None:
            try:
                sr = analyze_stability_robustness(factor, forward_returns)
                extended_payload["stability"] = sr.to_dict()
            except Exception:
                pass
        if generate_factor_scorecard is not None:
            try:
                sc = generate_factor_scorecard(
                    operator.name,
                    factor,
                    forward_returns,
                    volume=volume_panel,
                    price=price_panel,
                    peer_factors=peer_factors,
                )
                extended_payload["scorecard"] = sc.to_dict()
            except Exception:
                pass

        if extended_payload:
            meta["extended_metrics"] = extended_payload

        store_factor("generated", operator.name, factor, meta=meta, root=root)
        # Dual-write into the new factor library so the factor also shows up
        # under the `mined` catalog category. Best-effort; never raises.
        try:
            from quant.services.factor_library_adapter import mirror_factor

            # Mirror into a library DB scoped to `root` when one is given, so
            # custom roots (and tests) stay isolated from the global library.
            lib_db = str(Path(root) / "factor_library.db") if root is not None else None
            mirror_factor(
                name=str(operator.name),
                formula=str(meta.get("formula", "")),
                metrics=metrics,
                code=str(meta.get("code", "")),
                effectiveness=str(effectiveness),
                source="generated",
                db_path=lib_db,
            )
        except Exception:
            logger.debug("factor library dual-write skipped", exc_info=True)
        saved.append(
            {
                "id": f"generated/{operator.name}",
                "name": operator.name,
                "category": "generated",
                "formula": meta["formula"],
                "metrics": metrics,
                "score": diagnostics.composite_score,
                "effectiveness": effectiveness,
                "preprocessing": preprocessing,
                "decay": decay_payload,
            }
        )
    return saved, counts


def _validate_template_limit(template_limit: int) -> None:
    if not isinstance(template_limit, int) or not 1 <= template_limit <= 10:
        raise ConfigurationError("template_limit must be between 1 and 10")


def _dedupe_candidates(candidates: list[OperatorSpec]) -> list[OperatorSpec]:
    """按因子名去重，保留先出现的候选。

    模板/DSL 候选可能与内置生成器重名（如 momentum_20），重复计入会带来
    重复计算与歧义 id，因此统一在此处消重。
    """
    seen: set[str] = set()
    unique: list[OperatorSpec] = []
    for spec in candidates:
        name = str(getattr(spec, "name", "") or "")
        if name:
            if name in seen:
                continue
            seen.add(name)
        unique.append(spec)
    return unique


def _build_candidates(
    *,
    window_step: int,
    dsl_expressions: list[str] | None,
    panel: dict[str, pd.DataFrame],
    preprocessing: str,
    include_templates: bool,
    template_limit: int,
) -> list[OperatorSpec]:
    """Build and deduplicate built-in, DSL, and template candidates."""
    candidates = build_candidate_operators(window_step=window_step)
    if dsl_expressions:
        candidates.extend(
            build_dsl_candidates(
                dsl_expressions,
                panel=panel,
                preprocessing=preprocessing,
            )
        )
    if include_templates:
        _validate_template_limit(template_limit)
        from quant.factors.mining.dsl.templates.engine import (
            build_template_candidates,
            get_default_registry,
        )

        candidates.extend(
            build_template_candidates(
                get_default_registry(),
                max_per_template=template_limit,
            )
        )
    return _dedupe_candidates(candidates)


def _load_peer_factors(forward_returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    peers = {}
    try:
        from quant.services.factor_catalog import list_factor_catalog

        catalog = list_factor_catalog(category="generated")
        for factor in catalog.get("factors", [])[:5]:
            name = factor["id"]
            from quant.data.factor_store import load_factor_panel

            panel = load_factor_panel(name)
            if panel is not None and not panel.empty:
                aligned = panel.loc[forward_returns.index, forward_returns.columns]
                if not aligned.empty:
                    peers[name] = aligned
    except Exception:
        pass
    return peers


def mine_generated_factors(
    panel: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    *,
    max_factors: int = 10,
    min_icir: float = 0.15,
    max_pair_corr: float = 0.7,
    window_step: int = 5,
    validation_ratio: float = 0.2,
    preprocessing: str = "winsorize+standardize",
    holding_periods: tuple[int, ...] = (1, 5, 10, 20),
    rolling_window: int = 252,
    root: Path | str | None = None,
    dsl_expressions: list[str] | None = None,
    include_templates: bool = False,
    template_limit: int = 3,
    persist_results: bool = True,
) -> dict[str, Any]:
    """Evaluate, rank, de-correlate, and persist generated factors."""
    _validate_mining_options(
        max_factors=max_factors,
        min_icir=min_icir,
        max_pair_corr=max_pair_corr,
        validation_ratio=validation_ratio,
    )
    _validate_rolling_window(rolling_window)
    _validate_preprocessing(preprocessing)
    _validate_holding_periods(holding_periods)
    candidates = _build_candidates(
        window_step=window_step,
        dsl_expressions=dsl_expressions,
        panel=panel,
        preprocessing=preprocessing,
        include_templates=include_templates,
        template_limit=template_limit,
    )
    trial_ledger = TrialLedger("advanced_mining_greedy")
    evaluated = _evaluate_candidates(
        candidates,
        panel,
        forward_returns,
        validation_ratio=validation_ratio,
        preprocessing=preprocessing,
        trial_ledger=trial_ledger,
    )
    evaluated.sort(
        key=lambda item: (
            -item[1].composite_score,
            -abs(item[1].validation_icir),
            item[0].name,
        )
    )

    selected, selected_names = _select_factors(
        evaluated,
        max_factors=max_factors,
        min_icir=min_icir,
        max_pair_corr=max_pair_corr,
        index=forward_returns.index,
    )
    # Prepare data for extended metrics
    volume_panel = panel.get("volume")
    # Load peer factors for crowding analysis
    peer_factors = _load_peer_factors(forward_returns)

    candidates = []
    if persist_results:
        saved, counts = _save_selected_factors(
            selected,
            price_panel=panel["close"],
            forward_returns=forward_returns,
            volume_panel=volume_panel,
            peer_factors=peer_factors,
            holding_periods=holding_periods,
            preprocessing=preprocessing,
            rolling_window=rolling_window,
            root=root,
        )
    else:
        saved = []
        counts = {"strong": 0, "watch": 0, "invalid": 0}
        for operator, diagnostics, factor in selected or evaluated[:max_factors]:
            effectiveness = _effectiveness(diagnostics)
            counts[effectiveness] += 1
            meta, metrics = _factor_meta(operator, diagnostics, effectiveness)

            def build_factor(
                panel: dict[str, pd.DataFrame],
                op: OperatorSpec = operator,
                prep: str = preprocessing,
            ) -> pd.DataFrame:
                values = op.apply(panel["close"], panel.get("volume"))
                return _preprocess_factor_panel(values, prep)

            candidates.append(
                {
                    "id": f"generated/{operator.name}",
                    "name": operator.name,
                    "category": "generated",
                    "formula": meta["formula"],
                    "metrics": metrics,
                    "score": diagnostics.composite_score,
                    "effectiveness": effectiveness,
                    "preprocessing": preprocessing,
                    "factor_panel": factor,
                    "factor_builder": build_factor,
                    "parameters": {
                        "operator": operator.name,
                        "window": operator.default_n,
                        "preprocessing": preprocessing,
                    },
                }
            )
    ranked = _ranked_evaluated(evaluated)
    for item in ranked:
        item["selected"] = item["name"] in selected_names

    return {
        "ok": True,
        "candidates_evaluated": len(evaluated),
        "saved_count": len(saved),
        "saved": saved,
        "candidates": candidates,
        "evaluated": ranked,
        "counts": counts,
        "trial_ledger": trial_ledger.to_dict(),
        "persisted": persist_results,
    }


# ─── Asynchronous Mining ────────────────────────────────────────────────────

# ─── Asynchronous Mining ────────────────────────────────────────────────────


class TaskCancelled(MiningCancelled):
    """Raised at a cooperative checkpoint after cancellation was requested."""


class TaskStateError(ValueError):
    """A task command is incompatible with its current lifecycle state."""

    def __init__(self, code: str, *, status: str | None = None):
        super().__init__(code)
        self.code = code
        self.status = status


@dataclass
class MiningTask:
    """Represents an asynchronous mining task."""

    task_id: str
    input_params: dict[str, Any]
    status: str = "pending"
    progress: float = 0.0
    result: dict[str, Any] | None = None
    error: str | None = None
    stage: str = "queued"
    stage_history: list[dict[str, Any]] = field(default_factory=list)
    idempotency_key: str | None = None
    request_fingerprint: str | None = None
    attempt: int = 1
    parent_task_id: str | None = None
    root_task_id: str | None = None
    retried_task_id: str | None = None
    cancel_requested_at: str | None = None
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    updated_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))


class MiningTaskManager:
    """Manages asynchronous mining tasks with persistence."""

    def __init__(self, storage_path: Path | str | None = None):
        self._tasks: dict[str, MiningTask] = {}
        self._retry_callbacks: dict[str, Any] = {}
        self._lock = threading.RLock()
        self.storage_path = Path(storage_path) if storage_path else None
        if self.storage_path and self.storage_path.exists():
            self._load_from_disk(mark_interrupted=True)

    @staticmethod
    def _fingerprint(input_params: dict[str, Any]) -> str:
        payload = json.dumps(
            input_params,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _idempotency_key(value: str | None) -> str | None:
        if value is None:
            return None
        key = str(value).strip()
        if not 1 <= len(key) <= 128 or any(char.isspace() for char in key):
            raise ValueError("idempotency_key_must_be_1_to_128_visible_characters")
        return key

    def _load_from_disk(self, *, mark_interrupted: bool = False) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        try:
            data = self._read_storage()
            loaded: dict[str, MiningTask] = {}
            recovered = False
            for task_id, task_data in data.items():
                task = MiningTask(**task_data)
                task.root_task_id = task.root_task_id or task.task_id
                if mark_interrupted and task.status in {
                    "pending",
                    "running",
                    "cancelling",
                }:
                    previous_stage = task.stage
                    task.status = "interrupted"
                    task.stage = "interrupted"
                    task.error = "process_restarted"
                    task.updated_at = time.strftime("%Y-%m-%dT%H:%M:%S")
                    task.stage_history.append(
                        {
                            "stage": "interrupted",
                            "from_stage": previous_stage,
                            "status": "interrupted",
                            "at": task.updated_at,
                            "error": task.error,
                        }
                    )
                    recovered = True
                loaded[task_id] = task
            with self._lock:
                self._tasks.update(loaded)
                if recovered:
                    self._save_to_disk()
        except Exception:
            logger.exception("Failed to load mining tasks from %s", self.storage_path)

    def _read_storage(self) -> dict[str, Any]:
        assert self.storage_path is not None
        with self.storage_path.open(encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise TypeError("mining task store must contain a JSON object")
        return data

    def _save_to_disk(self) -> None:
        if not self.storage_path:
            return
        temporary = self.storage_path.with_name(self.storage_path.name + ".tmp")
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            data = {task_id: asdict(task) for task_id, task in self._tasks.items()}
            with temporary.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            temporary.replace(self.storage_path)
        except Exception:
            logger.exception("Failed to save mining tasks to %s", self.storage_path)
            raise

    def _create_task_locked(
        self,
        input_params: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        parent_task_id: str | None = None,
        root_task_id: str | None = None,
        attempt: int = 1,
    ) -> MiningTask:
        task_id = str(uuid.uuid4())
        task = MiningTask(
            task_id=task_id,
            input_params=copy.deepcopy(input_params),
            idempotency_key=idempotency_key,
            request_fingerprint=self._fingerprint(input_params),
            attempt=attempt,
            parent_task_id=parent_task_id,
            root_task_id=root_task_id or task_id,
        )
        task.stage_history.append(
            {
                "stage": "queued",
                "status": "pending",
                "at": task.created_at,
                "error": None,
            }
        )
        self._tasks[task_id] = task
        return task

    def get_or_create_task(
        self,
        input_params: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> tuple[str, bool]:
        """Return ``(task_id, created)`` without double-starting replays."""
        key = self._idempotency_key(idempotency_key)
        fingerprint = self._fingerprint(input_params)
        with self._lock:
            if key is not None:
                for existing in self._tasks.values():
                    if existing.idempotency_key != key:
                        continue
                    if existing.request_fingerprint != fingerprint:
                        raise ValueError("idempotency_key_payload_mismatch")
                    return existing.task_id, False
            task = self._create_task_locked(input_params, idempotency_key=key)
            self._save_to_disk()
            return task.task_id, True

    def create_task(
        self,
        input_params: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> str:
        return self.get_or_create_task(input_params, idempotency_key=idempotency_key)[0]

    def get_task(self, task_id: str) -> MiningTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def update_task(
        self,
        task_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        input_params: dict[str, Any] | None = None,
        stage: str | None = None,
    ) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return False
            if (
                status is not None
                and task.status in {"completed", "failed", "cancelled", "interrupted"}
                and status != task.status
            ):
                return False
            if input_params is not None:
                task.input_params = input_params
            if task.status == "cancelling" and status == "completed":
                status = "cancelled"
                result = None
                progress = task.progress
            elif task.status == "cancelling" and status in {"pending", "running"}:
                status = "cancelling"
            if status is not None:
                task.status = status
            if progress is not None:
                task.progress = progress
            if result is not None:
                task.result = result
            if error is not None:
                task.error = error
            next_stage = stage.strip() if stage is not None else None
            if next_stage is None and status in {
                "completed",
                "failed",
                "cancelled",
                "interrupted",
            }:
                next_stage = status
            elif next_stage is None and status == "running" and task.stage == "queued":
                next_stage = "running"
            previous_stage = task.stage
            previous_status = task.status
            if next_stage:
                task.stage = next_stage
            task.updated_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            if next_stage and (
                next_stage != previous_stage
                or status in {"completed", "failed", "cancelled", "interrupted"}
                and status != previous_status
            ):
                task.stage_history.append(
                    {
                        "stage": next_stage,
                        "from_stage": previous_stage,
                        "status": task.status,
                        "at": task.updated_at,
                        "error": task.error,
                    }
                )
            self._save_to_disk()
            if task.status in {"completed", "cancelled", "interrupted"}:
                self._retry_callbacks.pop(task_id, None)
            return True

    def list_tasks(self) -> list[MiningTask]:
        with self._lock:
            return list(self._tasks.values())

    def register_retry(self, task_id: str, starter: Any) -> None:
        """Register process-local recovery for failed in-memory/snapshot runs."""
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(task_id)
            self._retry_callbacks[task_id] = starter

    def can_retry(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            return bool(
                task
                and task.status == "failed"
                and not task.retried_task_id
                and task_id in self._retry_callbacks
            )

    @staticmethod
    def can_cancel(task: MiningTask) -> bool:
        supported = (
            task.input_params.get("engine") in {"gp_v2", "research"}
            or task.input_params.get("kind") == "nightly_research"
        )
        return supported and task.status in {"pending", "running", "cancelling"}

    def retry_task(self, task_id: str) -> str:
        with self._lock:
            source = self._tasks.get(task_id)
            if source is None:
                raise KeyError(task_id)
            if source.retried_task_id:
                return source.retried_task_id
            if source.status != "failed":
                raise TaskStateError(
                    "only_failed_tasks_can_be_retried", status=source.status
                )
            starter = self._retry_callbacks.get(task_id)
            if starter is None:
                raise TaskStateError(
                    "retry_unavailable_after_restart", status=source.status
                )
            task = self._create_task_locked(
                source.input_params,
                parent_task_id=source.task_id,
                root_task_id=source.root_task_id or source.task_id,
                attempt=source.attempt + 1,
            )
            source.retried_task_id = task.task_id
            self._save_to_disk()
        try:
            starter(task.task_id)
        except Exception as exc:
            self.update_task(task.task_id, status="failed", error=str(exc))
            raise
        with self._lock:
            self._retry_callbacks.pop(task_id, None)
        return task.task_id

    def request_cancel(self, task_id: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            if task.status == "cancelling":
                return
            if task.status not in {"pending", "running"}:
                raise TaskStateError("task_is_not_cancellable", status=task.status)
            if not self.can_cancel(task):
                raise TaskStateError(
                    "task_cancellation_not_supported", status=task.status
                )
            previous_stage = task.stage
            task.status = "cancelling"
            task.stage = "cancelling"
            task.cancel_requested_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            task.updated_at = task.cancel_requested_at
            task.stage_history.append(
                {
                    "stage": "cancelling",
                    "from_stage": previous_stage,
                    "status": "cancelling",
                    "at": task.updated_at,
                    "error": None,
                }
            )
            self._save_to_disk()

    def cancel_task(self, task_id: str) -> bool:
        """Compatibility wrapper for callers using the original command API."""
        self.request_cancel(task_id)
        return True

    def raise_if_cancelled(self, task_id: str) -> None:
        """Cooperative checkpoint used by workers and generation callbacks."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            if task.status == "cancelled":
                raise TaskCancelled(task_id)
            if task.status != "cancelling":
                return
            previous_stage = task.stage
            task.status = "cancelled"
            task.stage = "cancelled"
            task.result = None
            task.updated_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            task.stage_history.append(
                {
                    "stage": "cancelled",
                    "from_stage": previous_stage,
                    "status": "cancelled",
                    "at": task.updated_at,
                    "error": None,
                }
            )
            self._save_to_disk()
            self._retry_callbacks.pop(task_id, None)
        raise TaskCancelled(task_id)

    def refresh(self) -> None:
        """Reload tasks without mistaking this live process for a restart."""
        with self._lock:
            self._load_from_disk()


_DEFAULT_TASK_MANAGER: MiningTaskManager | None = None
_DEFAULT_TASK_MANAGER_LOCK = threading.Lock()


def get_default_task_manager() -> MiningTaskManager:
    """返回进程内共享的挖掘任务管理器。

    HTTP 提交、进度查询、任务历史与 SSE 推送必须复用同一实例，否则查询端
    永远看不到提交端创建的任务。设置 QUANT_MINING_TASKS 环境变量可开启跨进程持久化。
    """
    global _DEFAULT_TASK_MANAGER
    if _DEFAULT_TASK_MANAGER is None:
        with _DEFAULT_TASK_MANAGER_LOCK:
            if _DEFAULT_TASK_MANAGER is None:
                import os

                storage = os.environ.get("QUANT_MINING_TASKS") or None
                _DEFAULT_TASK_MANAGER = MiningTaskManager(storage_path=storage)
    return _DEFAULT_TASK_MANAGER


def mine_generated_factors_async(
    panel: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame | None,
    *,
    max_factors: int = 10,
    min_icir: float = 0.15,
    max_pair_corr: float = 0.7,
    window_step: int = 5,
    validation_ratio: float = 0.2,
    preprocessing: str = "winsorize+standardize",
    holding_periods: tuple[int, ...] = (1, 5, 10, 20),
    rolling_window: int = 252,
    root: Path | str | None = None,
    task_manager: MiningTaskManager | None = None,
    dsl_expressions: list[str] | None = None,
    include_templates: bool = False,
    template_limit: int = 3,
) -> str:
    storage_path = None
    if root is not None:
        storage_path = Path(root) / "tasks.json"
    if task_manager is None:
        task_manager = (
            MiningTaskManager(storage_path=storage_path)
            if storage_path is not None
            else get_default_task_manager()
        )
    input_params = {
        "max_factors": max_factors,
        "min_icir": min_icir,
        "max_pair_corr": max_pair_corr,
        "window_step": window_step,
        "validation_ratio": validation_ratio,
        "preprocessing": preprocessing,
        "holding_periods": holding_periods,
        "rolling_window": rolling_window,
        "dsl_expressions": dsl_expressions,
        "include_templates": include_templates,
        "template_limit": template_limit,
    }
    task_id = task_manager.create_task(input_params)

    def _run_mining() -> None:
        task_manager.update_task(task_id, status="running", progress=0.1)
        try:
            result = mine_generated_factors(
                panel=panel,
                forward_returns=forward_returns,
                max_factors=max_factors,
                min_icir=min_icir,
                max_pair_corr=max_pair_corr,
                window_step=window_step,
                validation_ratio=validation_ratio,
                preprocessing=preprocessing,
                holding_periods=holding_periods,
                rolling_window=rolling_window,
                root=root,
                dsl_expressions=dsl_expressions,
                include_templates=include_templates,
                template_limit=template_limit,
            )
            task_manager.update_task(
                task_id, status="completed", progress=1.0, result=result
            )
        except Exception as e:
            task_manager.update_task(
                task_id, status="failed", progress=1.0, error=str(e)
            )

    thread = threading.Thread(target=_run_mining, daemon=True)
    thread.start()
    return task_id
