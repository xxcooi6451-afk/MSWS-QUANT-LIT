"""自主因子研究任务服务：提交 / 回放 / 候选详情 / 晋级。"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from quant.factors.lifecycle import (
    FactorLifecycleManager,
    LifecycleApproval,
    LifecycleTransitionError,
)
from quant.factors.mining.factor_library.models import (
    FactorCategory,
    FactorFormula,
    FactorLifecycleState,
    FactorLineage,
    FactorMetrics,
    FactorRecord,
    FactorStatus,
)
from quant.factors.mining.research_runner import (
    FactorResearchRunner,
    _sequential_receipt_verified,
)
from quant.services.factor_mining import (
    MiningTaskManager,
    TaskCancelled,
    get_default_task_manager,
)

if TYPE_CHECKING:
    from quant.factors.mining.factor_library import FactorStorage

logger = logging.getLogger(__name__)

_DEFAULT_SERVICE: ResearchRunService | None = None
_DEFAULT_SERVICE_LOCK = threading.Lock()


def _as_metrics(oos: dict[str, Any] | None) -> FactorMetrics:
    oos = dict(oos or {})
    return FactorMetrics(
        ic_mean=float(oos.get("ic_mean") or 0.0),
        icir=float(oos.get("icir") or 0.0),
        stability=float(oos.get("stability") or 0.0),
        p_value=float(oos.get("p_value") or 1.0),
        composite_score=float(oos.get("composite_score") or 0.0),
        n_samples=int(oos.get("n_samples") or 0),
    )


def _promotion_ids(record: dict[str, Any]) -> set[str]:
    candidates = list(record.get("candidates") or [])
    ids = {str(x) for x in (record.get("simulation_candidates") or [])}
    ids |= {str(x) for x in (record.get("active_candidates") or [])}
    for candidate in candidates:
        if candidate.get("promotion_status") in {
            "simulation_eligible", "active",
        }:
            ids.add(str(candidate.get("candidate_id")))
    return ids


def _apply_sequential_gate(record: dict[str, Any], run_id: str) -> dict[str, Any]:
    """交叉核验序贯回执；缺失/伪造 → research_only。"""
    out = deepcopy(record)
    candidates = [dict(c) for c in (out.get("candidates") or [])]
    promotion_ids = _promotion_ids(out)
    candidate_ids = {str(c.get("candidate_id")) for c in candidates}
    verified = (not promotion_ids.difference(candidate_ids)) and all(
        _sequential_receipt_verified(out, candidate, str(run_id))
        for candidate in candidates
        if str(candidate.get("candidate_id")) in promotion_ids
    )
    if promotion_ids and not verified:
        downgraded = []
        for candidate in candidates:
            item = dict(candidate)
            if str(item.get("candidate_id")) in promotion_ids:
                item["promotion_status"] = "research_only"
                blocks = list(item.get("promotion_blocks") or [])
                if "sequential_receipt_unverified" not in blocks:
                    blocks.append("sequential_receipt_unverified")
                item["promotion_blocks"] = blocks
            downgraded.append(item)
        out["candidates"] = downgraded
        out["simulation_candidates"] = []
        out["active_candidates"] = []
        out["legacy_unverified"] = True
    else:
        out["candidates"] = candidates
    out["factors"] = list(out.get("candidates") or [])
    return out


def _rewrite_run_ids(record: dict[str, Any], run_id: str) -> dict[str, Any]:
    """将嵌套 run_id / research_run_id 对齐到任务 id，便于序贯核验。"""
    out = deepcopy(record)
    out["run_id"] = run_id
    ledger = dict(out.get("global_ledger") or {})
    if ledger:
        ledger["run_id"] = run_id
        out["global_ledger"] = ledger
    sequential = dict(out.get("sequential_validation") or {})
    if sequential:
        out["sequential_validation"] = sequential
    patched = []
    for candidate in out.get("candidates") or []:
        item = dict(candidate)
        item["research_run_id"] = run_id
        decision = dict(item.get("sequential_validation") or {})
        if decision:
            decision["run_id"] = run_id
            item["sequential_validation"] = decision
        patched.append(item)
    out["candidates"] = patched
    return out


def _hypothesis_for(
    record: dict[str, Any], candidate: dict[str, Any],
) -> dict[str, Any]:
    expression = candidate.get("expression") or candidate.get("formula") or ""
    for hyp in record.get("proposal_hypotheses") or []:
        if hyp.get("expression") == expression or hyp.get("canonical") == expression:
            return dict(hyp)
    return {
        "expression": expression,
        "canonical": expression,
        "parent_ids": [],
        "ast_hash": "",
        "hypothesis": "",
    }


def _trial_for(
    record: dict[str, Any], candidate: dict[str, Any],
) -> dict[str, Any]:
    trial_id = candidate.get("trial_id")
    ledger = record.get("trial_ledger") or {}
    for trial in ledger.get("trials") or []:
        if str(trial.get("trial_id")) == str(trial_id):
            return dict(trial)
    return {}


def _resolve_panel_inputs(
    panel: Any,
    forward_returns: Any,
    panel_loader: Callable[[], tuple[Any, Any, str | None]] | None,
) -> tuple[Any, Any]:
    local_panel = panel
    local_returns = forward_returns
    if panel_loader is not None:
        loaded_panel, loaded_returns, error = panel_loader()
        if error:
            raise RuntimeError(error)
        local_panel = loaded_panel
        local_returns = loaded_returns
    if local_panel is None:
        local_panel = {}
    if local_returns is None:
        local_returns = pd.DataFrame()
    return local_panel, local_returns


class ResearchRunService:
    """Wrap FactorResearchRunner with shared MiningTaskManager lifecycle."""

    def __init__(
        self,
        *,
        task_manager: MiningTaskManager | None = None,
        runner_factory: Callable[[], Any] | None = None,
        storage: FactorStorage | None = None,
        worker: Callable[[Callable[[], None]], Any] | None = None,
        relation_provider: Callable[[str], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.task_manager = task_manager or get_default_task_manager()
        self.runner_factory = runner_factory or FactorResearchRunner
        self.storage = storage
        self.worker = worker or (lambda callback: callback())
        self.relation_provider = relation_provider

    def submit(
        self,
        panel: Any = None,
        forward_returns: Any = None,
        *,
        methods: list[str] | None = None,
        method_configs: dict[str, dict[str, Any]] | None = None,
        snapshot_metadata: dict[str, Any] | None = None,
        seed: int | None = None,
        panel_loader: Callable[[], tuple[Any, Any, str | None]] | None = None,
        holdout_fraction: float = 0.2,
        forward_days: int = 1,
        validation_ratio: float = 0.25,
        n_workers: int = 1,
        market_context: Any = None,
        budget: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        metadata: dict[str, Any] | None = None,
        **extra: Any,
    ) -> str:
        params: dict[str, Any] = {
            "engine": "research",
            "kind": "nightly_research",
            "methods": list(methods or ["gp"]),
            "method_configs": dict(method_configs or {}),
            "snapshot_metadata": dict(snapshot_metadata or {}),
            "seed": seed,
            "holdout_fraction": holdout_fraction,
            "forward_days": forward_days,
            "validation_ratio": validation_ratio,
            "n_workers": n_workers,
            "market_context": market_context,
            "budget": dict(budget or {}),
            "metadata": dict(metadata or {}),
        }
        params.update(extra)
        task_id, created = self.task_manager.get_or_create_task(
            params, idempotency_key=idempotency_key,
        )
        if not created:
            return task_id

        def starter(run_task_id: str) -> None:
            self.worker(
                lambda: self._execute(
                    run_task_id,
                    panel=panel,
                    forward_returns=forward_returns,
                    panel_loader=panel_loader,
                    params=params,
                )
            )

        self.task_manager.register_retry(task_id, starter)
        starter(task_id)
        return task_id

    def _execute(
        self,
        task_id: str,
        *,
        panel: Any,
        forward_returns: Any,
        panel_loader: Callable[[], tuple[Any, Any, str | None]] | None,
        params: dict[str, Any],
    ) -> None:
        manager = self.task_manager
        try:
            manager.update_task(task_id, status="running", stage="validation")
            manager.raise_if_cancelled(task_id)

            local_panel, local_returns = _resolve_panel_inputs(
                panel, forward_returns, panel_loader
            )

            manager.update_task(task_id, status="running", stage="search", progress=0.2)
            manager.raise_if_cancelled(task_id)

            runner = self.runner_factory()
            run_kwargs = {
                "methods": params.get("methods"),
                "method_configs": params.get("method_configs"),
                "holdout_fraction": params.get("holdout_fraction", 0.2),
                "forward_days": params.get("forward_days", 1),
                "validation_ratio": params.get("validation_ratio", 0.25),
                "n_workers": params.get("n_workers", 1),
                "market_context": params.get("market_context"),
                "snapshot_metadata": params.get("snapshot_metadata"),
                "seed": params.get("seed"),
                "save_results": False,
                "run_id": task_id,
            }
            # Drop Nones so fake runners stay flexible
            run_kwargs = {k: v for k, v in run_kwargs.items() if v is not None}
            runner.run(local_panel, local_returns, **run_kwargs)

            manager.raise_if_cancelled(task_id)
            manager.update_task(
                task_id, status="running", stage="candidate_persist", progress=0.8,
            )

            record = runner.replay(task_id)
            record = _rewrite_run_ids(record, task_id)
            if self.storage is not None:
                self._persist_candidates(record, task_id)

            manager.update_task(
                task_id,
                status="completed",
                stage="completed",
                progress=1.0,
                result={
                    "run_id": task_id,
                    "n_candidates": len(record.get("candidates") or []),
                },
            )
        except TaskCancelled:
            # raise_if_cancelled already marked cancelled
            return
        except Exception as exc:
            logger.exception("research run failed: %s", task_id)
            manager.update_task(task_id, status="failed", error=str(exc))

    def _persist_candidates(self, record: dict[str, Any], run_id: str) -> None:
        assert self.storage is not None
        fingerprint = (
            ((record.get("replay") or {}).get("inputs") or {}).get("data_fingerprint")
            or ((record.get("data_provenance") or {}).get("snapshot_id"))
            or run_id
        )
        for candidate in record.get("candidates") or []:
            candidate_id = str(candidate.get("candidate_id") or "")
            if not candidate_id:
                continue
            hyp = _hypothesis_for(record, candidate)
            oos = ((candidate.get("validation") or {}).get("oos") or {})
            metrics = _as_metrics(oos)
            status = FactorStatus.VALID if metrics.icir > 0 else FactorStatus.PENDING
            record_obj = FactorRecord(
                factor_id=candidate_id,
                name=candidate_id,
                formula=FactorFormula(
                    expression=str(candidate.get("expression") or ""),
                ),
                lineage=FactorLineage(
                    source="research",
                    parent_ids=list(hyp.get("parent_ids") or []),
                    search_id=run_id,
                ),
                category=FactorCategory.MACHINE_LEARNED,
                status=status,
                lifecycle_state=FactorLifecycleState.RESEARCH,
                lifecycle_version=0,
                metrics=metrics,
                notes=str(hyp.get("hypothesis") or ""),
            )
            self.storage.save(record_obj)
            self.storage.append_validation(
                record_obj,
                metrics,
                context="research_oos",
                data_fingerprint=str(fingerprint),
                provenance={
                    "research_run_id": run_id,
                    "promotion_status": candidate.get("promotion_status"),
                },
            )

    def _load_record(self, run_id: str) -> dict[str, Any]:
        runner = self.runner_factory()
        record = runner.replay(run_id)
        return _apply_sequential_gate(_rewrite_run_ids(record, run_id), run_id)

    def research_run(self, run_id: str) -> dict[str, Any]:
        record = self._load_record(run_id)
        record["ok"] = True
        return record

    def candidate(self, run_id: str, candidate_id: str) -> dict[str, Any]:
        record = self._load_record(run_id)
        found = None
        for item in record.get("candidates") or []:
            if str(item.get("candidate_id")) == str(candidate_id):
                found = dict(item)
                break
        if found is None:
            raise KeyError(candidate_id)

        hyp = _hypothesis_for(record, found)
        trial = _trial_for(record, found)
        ledger = record.get("trial_ledger") or {}
        provenance = record.get("data_provenance") or {}
        replay = record.get("replay") or {}
        snapshot = dict(provenance)
        snap_meta = ((replay.get("params") or {}).get("snapshot_metadata") or {})
        snapshot.setdefault("snapshot_id", snap_meta.get("snapshot_id"))
        if replay.get("inputs"):
            snapshot.setdefault(
                "data_fingerprint",
                (replay.get("inputs") or {}).get("data_fingerprint"),
            )

        lifecycle = {
            "lifecycle_state": "research",
            "lifecycle_version": 0,
        }
        if self.storage is not None:
            stored = self.storage.get(candidate_id)
            if stored is not None:
                lifecycle = {
                    "lifecycle_state": stored.lifecycle_state.value,
                    "lifecycle_version": stored.lifecycle_version,
                }

        relations: list[dict[str, Any]] = []
        if self.relation_provider is not None:
            relations = list(self.relation_provider(candidate_id) or [])

        return {
            "ok": True,
            "candidate": found,
            "lineage": {
                "parent_ids": list(hyp.get("parent_ids") or []),
                "ast_hash": hyp.get("ast_hash") or "",
                "hypothesis": hyp.get("hypothesis") or "",
            },
            "data_snapshot": snapshot,
            "trial_family": {
                "trial_family": ledger.get("trial_family"),
                "n_trials": ledger.get("n_trials"),
                "n_evaluations": ledger.get("n_evaluations"),
                "coverage_status": ledger.get("coverage_status"),
                "trial": trial,
            },
            "cost": {
                "evaluations": int(trial.get("evaluation_count") or 0),
            },
            "lifecycle": lifecycle,
            "relations": relations,
        }

    def promote(
        self,
        run_id: str,
        candidate_id: str,
        *,
        target: str = "simulation",
        approval: LifecycleApproval | None = None,
        actor: str = "system",
        active_authorized: bool = False,
        now: datetime | None = None,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        target_name = str(target or "simulation").strip().lower() or "simulation"
        if target_name == "active" and not active_authorized:
            raise PermissionError("active permission required")
        if target_name not in {"simulation", "active"}:
            raise ValueError(f"unsupported promotion target: {target_name}")

        record = self._load_record(run_id)
        found = None
        for item in record.get("candidates") or []:
            if str(item.get("candidate_id")) == str(candidate_id):
                found = dict(item)
                break
        if found is None:
            raise KeyError(candidate_id)

        status = str(found.get("promotion_status") or "")
        if status not in {"simulation_eligible", "active"} and status != target_name:
            raise LifecycleTransitionError(
                "promotion_gate",
                f"candidate promotion_status={status} cannot promote to {target_name}",
            )
        if status == "research_only":
            raise LifecycleTransitionError(
                "promotion_gate", "research_only candidate cannot be promoted",
            )

        if self.storage is None:
            raise RuntimeError("factor storage is required for promotion")

        lifecycle = FactorLifecycleManager(self.storage)
        state = (
            FactorLifecycleState.ACTIVE
            if target_name == "active"
            else FactorLifecycleState.SIMULATION
        )
        lifecycle.transition(
            candidate_id,
            state,
            reason_code="research_promote",
            reason=f"promote to {target_name}",
            actor=actor,
            approval=approval,
            now=now,
            expected_version=expected_version,
            evidence={
                "research_run_id": run_id,
                "promotion_status": status,
            },
        )
        detail = self.candidate(run_id, candidate_id)
        # 保留研究侧 promotion_status（simulation_eligible），生命周期看 lifecycle
        detail["candidate"] = found
        return detail


def get_default_research_run_service() -> ResearchRunService:
    global _DEFAULT_SERVICE
    with _DEFAULT_SERVICE_LOCK:
        if _DEFAULT_SERVICE is None:
            _DEFAULT_SERVICE = ResearchRunService()
        return _DEFAULT_SERVICE


__all__ = [
    "ResearchRunService",
    "get_default_research_run_service",
]
