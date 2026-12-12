"""Production validation and promotion boundary for advanced factor research."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Iterable, Mapping
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from quant.common.reproducibility import (
    FinalHoldoutGuard,
    build_manifest,
    code_version,
    frame_fingerprint,
    load_manifest,
    panel_fingerprint,
    save_manifest,
)
from quant.config.feature_flags import flag
from quant.data.factor_store import store_factor
from quant.factors.mining.operators import OPERATORS, OPERATORS_BY_NAME
from quant.research.global_ledger import GlobalResearchLedger
from quant.research.hypothesis import (
    HypothesisSpec,
    HypothesisValidator,
    evaluate_falsification,
)
from quant.research.sequential import ALGORITHM, SequentialValidationGate
from quant.services.advanced_mining.pipeline import (
    run_advanced_factor_mining,
)
from quant.services.advanced_mining.statistical_corrections import (
    apply_multiple_testing_correction,
)
from quant.services.advanced_mining.unified_evaluator import (
    UnifiedEvaluator,
    evaluate_final_panel_metrics,
    evaluate_panel_validation,
)
from quant.services.factor_mining import _preprocess_factor_panel

if TYPE_CHECKING:
    from quant.evidence import EvidenceStore
    from quant.evidence.context import EvidenceResearchContext

RAW_PANEL_FIELDS = (
    "open", "high", "low", "close", "volume", "vwap", "turnover",
)
SEARCH_METHODS = frozenset({"gp", "bayes", "mcts", "greedy"})
MIN_VALIDATION_PERIODS = 20
MIN_HOLDOUT_PERIODS = 10
_SEARCH_PANEL_METRIC_EVALUATOR = evaluate_final_panel_metrics
_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _slice_panel(
    panel: Mapping[str, pd.DataFrame], start: int, stop: int | None = None,
) -> dict[str, pd.DataFrame]:
    return {name: frame.iloc[start:stop].copy() for name, frame in panel.items()}


def _validate_inputs(
    panel: Mapping[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    as_of: str | None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    missing = [name for name in RAW_PANEL_FIELDS if name not in panel]
    if missing:
        raise ValueError("Missing raw panel fields: " + ", ".join(missing))
    close = panel["close"]
    if not isinstance(close, pd.DataFrame) or len(close) < 60:
        raise ValueError("Factor research requires at least 60 panel dates")
    if close.index.has_duplicates or not close.index.is_monotonic_increasing:
        raise ValueError("Panel dates must be unique and sorted")
    if not close.columns.is_unique or len(close.columns) < 3:
        raise ValueError("Panel requires at least three unique assets")
    if as_of is not None:
        panel_dates = pd.DatetimeIndex(pd.to_datetime(close.index))
        visible_at = pd.Timestamp(as_of)
        if panel_dates.tz is None and visible_at.tzinfo is not None:
            visible_at = visible_at.tz_convert("UTC").tz_localize(None)
        elif panel_dates.tz is not None and visible_at.tzinfo is None:
            raise ValueError("Timezone-aware panel requires timezone-aware as_of")
        if (panel_dates > visible_at).any():
            raise ValueError("Panel contains data after as_of")

    validated: dict[str, pd.DataFrame] = {}
    for name in RAW_PANEL_FIELDS:
        frame = panel[name]
        if not isinstance(frame, pd.DataFrame) or not frame.index.equals(close.index):
            raise ValueError(f"Panel field {name} has a different date axis")
        if set(frame.columns) != set(close.columns):
            raise ValueError(f"Panel field {name} has a different asset universe")
        frame = frame.reindex(columns=close.columns)
        values = frame.to_numpy(dtype=float)
        if not pd.notna(values).all():
            raise ValueError(f"Panel field {name} contains missing values")
        finite = pd.Series(values.ravel()).map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        )
        if not finite.all():
            raise ValueError(f"Panel field {name} contains non-finite values")
        validated[name] = frame.copy()

    if not isinstance(forward_returns, pd.DataFrame):
        raise TypeError("forward_returns must be a DataFrame")
    if not forward_returns.index.equals(close.index):
        raise ValueError("forward_returns has a different date axis")
    if set(forward_returns.columns) != set(close.columns):
        raise ValueError("forward_returns has a different asset universe")
    return validated, forward_returns.reindex(columns=close.columns).copy()


def _materialize_candidate(
    candidate: Mapping[str, Any],
    panel: Mapping[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    *,
    reuse_panel: bool = True,
    start: int = 0,
) -> pd.DataFrame:
    factor = candidate.get("factor_panel") if reuse_panel else None
    if factor is None and candidate.get("factor_builder") is not None:
        factor = candidate["factor_builder"](panel)
    if factor is None:
        factor = UnifiedEvaluator(panel, forward_returns).evaluate_expression(
            str(candidate["expression"]),
        )
    if not isinstance(factor, pd.DataFrame) or factor.empty:
        raise ValueError("Candidate did not produce a non-empty factor panel")
    close = panel["close"].iloc[start:]
    if set(factor.columns) != set(close.columns):
        raise ValueError("Candidate factor panel is not aligned to the raw universe")
    if not close.index.isin(factor.index).all():
        raise ValueError("Candidate factor panel does not cover the validation window")
    # Rebuild on all history through the window end, then slice. Rolling factors
    # must not restart their lookback at an OOS or final-holdout boundary.
    return factor.reindex(index=close.index, columns=close.columns)


def _candidate_id(candidate: Mapping[str, Any]) -> str:
    identity = {
        "method": candidate.get("method"),
        "expression": candidate.get("expression"),
        "parameters": candidate.get("parameters", {}),
    }
    if candidate.get("hypothesis_id") is not None:
        identity["hypothesis_id"] = candidate["hypothesis_id"]
        identity["hypothesis_version"] = candidate["hypothesis_version"]
    payload = json.dumps(
        identity,
        sort_keys=True,
        default=str,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _ledger_structure_error(
    ledger: Mapping[str, Any], methods: list[str],
) -> str | None:
    if ledger.get("coverage_status") != "complete":
        return "incomplete_trial_ledger"
    trials = ledger.get("trials")
    if not isinstance(trials, list) or not trials:
        return "empty_trial_ledger"
    trial_ids = [str(item.get("trial_id", "")) for item in trials]
    if (
        any(not trial_id for trial_id in trial_ids)
        or len(set(trial_ids)) != len(trials)
    ):
        return "invalid_trial_ids"
    if int(ledger.get("n_trials", 0) or 0) != len(trials):
        return "trial_count_mismatch"
    if int(ledger.get("n_evaluations", 0) or 0) < len(trials):
        return "evaluation_count_mismatch"
    for method in methods:
        if not any(method in (item.get("sources") or []) for item in trials):
            return f"missing_method_ledger:{method}"
    return None


def _materialize_trial(
    trial: Mapping[str, Any],
    panel: Mapping[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
) -> pd.DataFrame:
    expression = str(trial.get("expression", ""))
    parameters = dict(trial.get("parameters") or {})
    sources = set(trial.get("sources") or [])
    if sources & {"bayes", "greedy"}:
        operator_name = str(parameters.get("operator") or expression)
        operator = OPERATORS_BY_NAME.get(operator_name)
        if operator is None:
            matches = [
                item for item in OPERATORS
                if operator_name.startswith(f"{item.name}_")
            ]
            operator = matches[0] if len(matches) == 1 else None
        if operator is not None:
            window = parameters.get("window")
            if window is not None:
                operator = replace(operator, default_n=int(window))
            factor = operator.apply(panel["close"], panel.get("volume"))
            return _preprocess_factor_panel(
                factor, str(parameters.get("preprocessing") or "none"),
            )
    return UnifiedEvaluator(panel, forward_returns).evaluate_expression(expression)


def _evaluate_search_trial_metrics(
    factor: pd.DataFrame, forward_returns: pd.DataFrame,
) -> dict[str, Any]:
    # Search-family recomputation is independent from final-holdout test
    # doubles and must always use the production metric implementation.
    return cast(
        "dict[str, Any]",
        _SEARCH_PANEL_METRIC_EVALUATOR(factor, forward_returns),
    )


def _recompute_trial_family(
    ledger: dict[str, Any],
    panel: Mapping[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
) -> None:
    """Use one search-window Rank IC contract for every declared hypothesis."""
    for trial in ledger["trials"]:
        try:
            factor = _materialize_trial(trial, panel, forward_returns)
            metrics = _evaluate_search_trial_metrics(factor, forward_returns)
            trial["p_value"] = float(metrics["p_value"])
            trial["n_periods"] = int(metrics["n_periods"])
            trial["status"] = "ok" if metrics["n_periods"] >= 2 else "insufficient"
            trial.pop("replay_error", None)
        except Exception as exc:
            trial["p_value"] = 1.0
            trial["n_periods"] = 0
            trial["status"] = "error"
            trial["replay_error"] = str(exc)


def _bind_candidate_trial(
    candidate: dict[str, Any], trials: list[dict[str, Any]],
) -> None:
    method = str(candidate.get("method"))
    parameters = dict(candidate.get("parameters") or {})
    expression = str(candidate.get("expression", ""))
    if method == "bayes":
        expression = str(parameters.get("operator") or expression)
    candidate_hash = None
    if method in {"gp", "mcts"}:
        from quant.factors.mining.canonical import normalize_expression

        with suppress(ValueError, SyntaxError, RecursionError):
            candidate_hash = normalize_expression(expression).ast_hash
    matches = [
        trial for trial in trials
        if method in (trial.get("sources") or [])
        and (
            str(trial.get("expression", "")) == expression
            or (
                candidate_hash is not None
                and str(trial.get("ast_hash", "")) == candidate_hash
            )
        )
    ]
    if method in {"bayes", "greedy"}:
        matches = [
            trial for trial in matches
            if all(
                key not in parameters
                or (trial.get("parameters") or {}).get(key) == parameters[key]
                for key in ("window", "preprocessing")
            )
        ]
    if len(matches) != 1:
        candidate["trial_id"] = None
        candidate["trial_binding_error"] = (
            "candidate_trial_missing" if not matches else "candidate_trial_ambiguous"
        )
        return
    trial = matches[0]
    candidate["trial_id"] = str(trial["trial_id"])
    candidate["hypothesis_id"] = trial.get("hypothesis_id")
    candidate["hypothesis_version"] = trial.get("hypothesis_version")
    candidate["hypothesis_spec"] = trial.get("hypothesis_spec")
    candidate["search_p_value"] = float(trial.get("p_value", 1.0))
    candidate["trial_binding_error"] = (
        None if trial.get("status") == "ok" else "candidate_trial_not_successful"
    )


def _apply_trial_family_fdr(
    candidates: list[dict[str, Any]],
    ledger: Mapping[str, Any],
    alpha: float,
) -> dict[str, Any]:
    trials = list(ledger["trials"])
    rejected, threshold = apply_multiple_testing_correction(
        [float(trial.get("p_value", 1.0)) for trial in trials],
        method="fdr_bh",
        alpha=alpha,
    )
    rejected_by_id = {
        str(trial["trial_id"]): bool(flag)
        for trial, flag in zip(trials, rejected, strict=True)
    }
    for candidate in candidates:
        candidate["fdr_rejected"] = rejected_by_id.get(
            str(candidate.get("trial_id")), False,
        )
    return {
        "alpha": float(alpha),
        "threshold": float(threshold),
        "rejected_count": sum(rejected),
        "candidate_rejected_count": sum(
            bool(candidate.get("fdr_rejected")) for candidate in candidates
        ),
        "n_tests": len(trials),
        "trial_family": "advanced_mining",
        "p_value_scope": "unified_search_window",
    }


def _candidate_run_record(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Serialize replayable candidate data without cached panels or callables."""
    keys = (
        "candidate_id", "research_run_id", "method", "expression", "formula",
        "parameters", "trial_id", "trial_binding_error", "score", "diagnostics",
        "search_p_value", "validation", "validation_error", "fdr_rejected",
        "sequential_validation", "final_holdout", "promotion_status",
        "promotion_blocks", "hypothesis_id", "hypothesis_version",
        "hypothesis_spec", "hypothesis_verdict",
    )
    return {key: candidate.get(key) for key in keys}


def _run_record_digest(record: Mapping[str, Any]) -> str:
    payload = json.dumps(
        record, sort_keys=True, ensure_ascii=False, default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _proposal_replay_params(
    proposer: Any,
    proposal_config: Any,
    results: Mapping[str, Any],
) -> dict[str, Any]:
    config = proposal_config or getattr(proposer, "config", None)
    if config is None:
        config_payload: dict[str, Any] = {}
    elif is_dataclass(config) and not isinstance(config, type):
        config_payload = asdict(config)
    elif isinstance(config, Mapping):
        config_payload = dict(config)
    else:
        config_payload = {
            "unsupported_config_type": (
                f"{type(config).__module__}.{type(config).__qualname__}"
            )
        }
    proposer_type = None
    if proposer is not None:
        proposer_type = f"{type(proposer).__module__}.{type(proposer).__qualname__}"
    elif proposal_config is not None:
        proposer_type = (
            "quant.services.advanced_mining.llm_proposer.FactorProposer"
        )
    payload = {
        "gp_seed_expressions": list(results.get("gp_seed_expressions") or []),
        "gp_seed_source": results.get("gp_seed_source"),
        "proposer_type": proposer_type,
        "proposal_config": config_payload,
    }
    hypotheses = {
        str(spec["content_hash"]): dict(spec)
        for proposal in results.get("proposal_hypotheses") or []
        if isinstance((spec := proposal.get("hypothesis_spec")), Mapping)
        and spec.get("status") == "ready"
    }
    if hypotheses:
        payload["hypotheses"] = [
            hypotheses[key] for key in sorted(hypotheses)
        ]
    if results.get("hypothesis_drafts"):
        payload["hypothesis_drafts"] = list(results["hypothesis_drafts"])
    context = dict(results.get("autonomous_context") or {})
    if context.get("deterministic_mutations"):
        payload.update(context)
    return payload


def _global_ledger_payload(
    ledger: Mapping[str, Any],
    candidates: list[dict[str, Any]],
    original_statuses: Mapping[str, str],
) -> dict[str, Any]:
    """Keep deterministic metrics while preserving run-specific verdicts."""
    payload = deepcopy(dict(ledger))
    candidates_by_trial = {
        str(candidate.get("trial_id")): candidate
        for candidate in candidates
        if candidate.get("trial_id")
    }
    preserved_negative = {"invalid", "error", "redundant", "decayed"}
    for trial in payload.get("trials") or []:
        trial_id = str(trial.get("trial_id", ""))
        original = original_statuses.get(trial_id)
        if original in preserved_negative:
            trial["status"] = original
            continue
        candidate = candidates_by_trial.get(trial_id)
        if candidate is None:
            continue
        if candidate.get("hypothesis_spec") is not None:
            trial["hypothesis_id"] = candidate.get("hypothesis_id")
            trial["hypothesis_version"] = candidate.get("hypothesis_version")
            trial["hypothesis_spec"] = candidate.get("hypothesis_spec")
        verdict = candidate.get("hypothesis_verdict")
        if isinstance(verdict, Mapping):
            trial["hypothesis_verdict"] = dict(verdict)
        blocks = {
            str(item) for item in candidate.get("promotion_blocks") or []
        }
        if candidate.get("validation_error"):
            trial["status"] = "error"
        elif isinstance(verdict, Mapping) and verdict.get("status") == "falsified":
            trial["status"] = "falsified"
        elif candidate.get("redundant") or any(
            "redundant" in block for block in blocks
        ):
            trial["status"] = "redundant"
        elif any("decayed" in block for block in blocks):
            trial["status"] = "decayed"
        elif candidate.get("fdr_rejected") is False:
            trial["status"] = "failed_fdr"
    return payload


def _sequential_receipt_verified(
    record: Mapping[str, Any],
    candidate: Mapping[str, Any],
    run_id: str,
) -> bool:
    """Bind a promotion to its own trial, decision, family and run receipts."""
    decision = candidate.get("sequential_validation") or {}
    sequential = record.get("sequential_validation") or {}
    global_receipt = record.get("global_ledger") or {}
    if not all(
        isinstance(item, Mapping)
        for item in (decision, sequential, global_receipt)
    ):
        return False
    trials = list((record.get("trial_ledger") or {}).get("trials") or [])
    evaluation_ids = list(global_receipt.get("evaluation_ids") or [])
    trial_positions = [
        index for index, trial in enumerate(trials)
        if str(trial.get("trial_id")) == str(candidate.get("trial_id"))
    ]
    if (
        len(trial_positions) != 1
        or len(evaluation_ids) != len(trials)
        or global_receipt.get("run_id") != run_id
    ):
        return False
    expected_evaluation_id = evaluation_ids[trial_positions[0]]
    return (
        decision.get("passed") is True
        and decision.get("status") == "accepted"
        and decision.get("algorithm") == ALGORITHM
        and sequential.get("algorithm") == ALGORITHM
        and decision.get("run_id") == run_id
        and decision.get("family_id")
        == sequential.get("family_id")
        == global_receipt.get("family_id")
        and decision.get("decision_id")
        in set(sequential.get("decision_ids") or [])
        and decision.get("evaluation_id") == expected_evaluation_id
    )


def _persist_candidates(
    candidates: list[dict[str, Any]],
    *,
    root: Path,
    run_id: str,
    data_fingerprint: str,
) -> tuple[int, int, set[str], list[str]]:
    simulation_saved = 0
    research_saved = 0
    failed: set[str] = set()
    warnings: list[str] = []
    for candidate in candidates:
        factor = candidate.get("factor_panel")
        if factor is None:
            continue
        eligible = candidate.get("promotion_status") == "simulation_eligible"
        zoo = "generated_advanced" if eligible else "research_advanced"
        candidate_id = str(candidate["candidate_id"])
        meta = {
            "formula": candidate.get("formula", candidate.get("expression", "")),
            "code": (
                f"# Research run: {run_id}\n"
                f"# Expression: {candidate.get('expression')}"
            ),
            "method": candidate.get("method"),
            "metrics": candidate.get("validation", {}),
            "final_holdout": candidate.get("final_holdout"),
            "fdr_rejected": bool(candidate.get("fdr_rejected")),
            "promotion_status": candidate.get("promotion_status"),
            "promotion_blocks": list(candidate.get("promotion_blocks", [])),
            "research_only": not eligible,
            "effectiveness": "simulation_candidate" if eligible else "research_only",
            "run_id": run_id,
            "candidate_id": candidate_id,
            "data_fingerprint": data_fingerprint,
        }
        try:
            store_factor(zoo, candidate_id, factor, meta=meta, root=root)
            if eligible:
                simulation_saved += 1
            else:
                research_saved += 1
        except Exception as exc:
            failed.add(candidate_id)
            warnings.append(f"Failed to save {candidate_id}: {exc}")
    return simulation_saved, research_saved, failed, warnings


class FactorResearchRunner:
    """Run search proposals through one deterministic validation/promotion gate."""

    def __init__(
        self,
        run_dir: Path | str | None = None,
        *,
        global_ledger: GlobalResearchLedger | None = None,
        global_ledger_path: Path | str | None = None,
        sequential_gate: SequentialValidationGate | None = None,
    ) -> None:
        if (
            sequential_gate is not None
            and global_ledger is not None
            and sequential_gate.ledger is not global_ledger
        ):
            raise ValueError("sequential_gate and global_ledger must share storage")
        self.run_dir = Path(run_dir or "runs/advanced_factor_research")
        self.sequential_gate = sequential_gate
        self.global_ledger = global_ledger or (
            sequential_gate.ledger if sequential_gate is not None else None
        )
        self.global_ledger_path = Path(
            global_ledger_path or self.run_dir / "global_research_ledger.db"
        )

    def _run_paths(self, run_id: str) -> tuple[Path, Path]:
        if not _RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError("run_id must be a portable 1-128 character identifier")
        return (
            self.run_dir / f"{run_id}.json",
            self.run_dir / f"{run_id}.results.json",
        )

    def _reserve_run_artifacts(self, run_id: str) -> tuple[Path, Path]:
        """Claim both output names before search or holdout access begins."""
        manifest_path, record_path = self._run_paths(run_id)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists() or record_path.exists():
            raise FileExistsError(f"Research run already exists: {run_id}")
        try:
            with manifest_path.open("x", encoding="utf-8") as handle:
                json.dump({"run_id": run_id, "status": "in_progress"}, handle)
            with record_path.open("x", encoding="utf-8") as handle:
                json.dump({"run_id": run_id, "status": "in_progress"}, handle)
        except FileExistsError as exc:
            raise FileExistsError(f"Research run already exists: {run_id}") from exc
        return manifest_path, record_path

    def replay(self, run_id: str) -> dict[str, Any]:
        """Verify and return a persisted run without consuming any holdout."""
        manifest_path, record_path = self._run_paths(str(run_id))
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("status") != "complete" or record.get("run_id") != run_id:
            raise ValueError(f"Research run is not complete: {run_id}")
        integrity_status = "legacy_unavailable"
        integrity = record.get("integrity")
        if integrity is not None:
            digest_record = dict(record)
            digest_record.pop("integrity", None)
            if (
                integrity.get("algorithm") != "sha256"
                or integrity.get("digest") != _run_record_digest(digest_record)
            ):
                raise ValueError("Run record integrity verification failed")
            integrity_status = "sha256_verified"
        manifest = load_manifest(manifest_path)
        if manifest.component != "factor_research_runner" or manifest.run_id != run_id:
            raise ValueError("Run manifest identity does not match the run record")
        expected_replay = {
            "seed": manifest.seed,
            "inputs": manifest.inputs,
            "params": manifest.params,
        }
        if record.get("replay") != expected_replay:
            raise ValueError("Run replay parameters do not match the manifest")
        recorded_manifest = record.get("run_manifest") or {}
        if recorded_manifest.get("fingerprint") != manifest.fingerprint:
            raise ValueError("Run manifest fingerprint does not match the record")
        methods = list(manifest.params.get("methods") or [])
        ledger_error = _ledger_structure_error(
            record.get("trial_ledger") or {}, methods,
        )
        if ledger_error and record.get("simulation_candidates"):
            raise ValueError(f"Run trial ledger is invalid: {ledger_error}")
        trial_ids = {
            str(item["trial_id"])
            for item in (record.get("trial_ledger") or {}).get("trials") or []
        }
        for candidate in record.get("candidates") or []:
            trial_id = candidate.get("trial_id")
            if trial_id is not None and str(trial_id) not in trial_ids:
                raise ValueError("Candidate refers to a trial outside the ledger")
        replayed = dict(record)
        replayed_candidates = list(record.get("candidates") or [])
        simulation_ids = set(record.get("simulation_candidates") or [])
        active_ids = set(record.get("active_candidates") or [])
        candidate_ids = {
            str(candidate.get("candidate_id"))
            for candidate in replayed_candidates
        }
        promotion_ids = simulation_ids | active_ids | {
            str(candidate.get("candidate_id"))
            for candidate in replayed_candidates
            if candidate.get("promotion_status") in {
                "simulation_eligible", "active",
            }
        }
        sequential_verified = not promotion_ids.difference(
            candidate_ids
        ) and all(
            _sequential_receipt_verified(record, candidate, str(run_id))
            for candidate in replayed_candidates
            if candidate.get("candidate_id") in promotion_ids
        )
        if promotion_ids and not sequential_verified:
            downgraded = []
            for candidate in replayed_candidates:
                item = dict(candidate)
                if item.get("candidate_id") in promotion_ids:
                    item["promotion_status"] = "research_only"
                    item["promotion_blocks"] = [
                        *list(item.get("promotion_blocks") or []),
                        "legacy_sequential_unverified",
                    ]
                downgraded.append(item)
            replayed_candidates = downgraded
            replayed["candidates"] = downgraded
            replayed["simulation_candidates"] = []
            replayed["active_candidates"] = []
            replayed["legacy_unverified"] = True
        replayed["factors"] = replayed_candidates
        replayed["replay_status"] = "read_only_verified"
        replayed["integrity_status"] = integrity_status
        replayed["run_record"] = {"path": str(record_path), "run_id": run_id}
        return replayed

    def run(
        self,
        panel: Mapping[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        *,
        methods: list[str] | None = None,
        method_configs: dict[str, dict[str, Any]] | None = None,
        holdout_fraction: float = 0.2,
        forward_days: int = 1,
        validation_ratio: float = 0.25,
        fdr_alpha: float = 0.1,
        cv_folds: int = 5,
        min_oos_icir: float = 0.0,
        min_cv_icir: float = 0.0,
        min_holdout_icir: float = 0.0,
        save_results: bool = False,
        factor_root: Path | str | None = None,
        run_id: str | None = None,
        seed: int | None = None,
        n_workers: int = 1,
        distributed_backend: str | None = None,
        gp_seed_expressions: list[str] | None = None,
        proposer: Any = None,
        proposal_config: Any = None,
        as_of: str | None = None,
        snapshot_metadata: Mapping[str, Any] | None = None,
        existing_factors: Iterable[Any] | None = None,
        market_context: str | None = None,
        evidence_store: EvidenceStore | None = None,
        global_ledger: GlobalResearchLedger | None = None,
        sequential_gate: SequentialValidationGate | None = None,
        research_plan: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if (
            global_ledger is not None
            and self.global_ledger is not None
            and global_ledger is not self.global_ledger
        ):
            raise ValueError("global_ledger was supplied at both init and run")
        if (
            sequential_gate is not None
            and self.sequential_gate is not None
            and sequential_gate is not self.sequential_gate
        ):
            raise ValueError("sequential_gate was supplied at both init and run")
        selected_sequential_gate = sequential_gate or self.sequential_gate
        selected_global_ledger = global_ledger or self.global_ledger
        if (
            selected_sequential_gate is not None
            and selected_global_ledger is not None
            and selected_sequential_gate.ledger is not selected_global_ledger
        ):
            raise ValueError("sequential_gate and global_ledger must share storage")
        if selected_sequential_gate is not None:
            selected_global_ledger = selected_sequential_gate.ledger
        sequential_enabled = (
            selected_sequential_gate is not None
            or flag("research.sequential_validation")
        )
        if research_plan is not None and not sequential_enabled:
            raise ValueError("research_plan requires sequential validation")
        if evidence_store is not None and market_context is not None:
            raise ValueError("evidence_store and market_context are mutually exclusive")
        if evidence_store is not None and not str(as_of or "").strip():
            raise ValueError("as_of is required when evidence_store is enabled")
        selected_methods = list(methods or ["gp", "bayes", "mcts", "greedy"])
        if not selected_methods or set(selected_methods) - SEARCH_METHODS:
            raise ValueError("Unsupported or empty research method set")
        if len(set(selected_methods)) != len(selected_methods):
            raise ValueError("Research methods must be unique")
        if not 0.0 <= holdout_fraction < 0.5:
            raise ValueError("holdout_fraction must be between 0 and 0.5")
        forward_days = int(forward_days)
        if forward_days < 1:
            raise ValueError("forward_days must be at least one")
        sequential_declaration = dict(research_plan or {})
        sequential_plan: dict[str, Any] | None = None
        if research_plan is not None:
            if sequential_declaration.get("target") != "forward_returns":
                raise ValueError("research_plan target must be forward_returns")
            horizon = sequential_declaration.get("horizon")
            if type(horizon) is not int or horizon != forward_days:
                raise ValueError("research_plan horizon must match forward_days")
            if sequential_declaration.get("algorithm", ALGORITHM) != ALGORITHM:
                raise ValueError("only linear_bonferroni_v1 is accepted")
            declaration = {
                key: value for key, value in sequential_declaration.items()
                if key not in {"alpha", "max_tests", "algorithm", "trial_family"}
            }
            display_name = str(
                sequential_declaration.get("trial_family")
                or declaration.get("research_program")
                or "research"
            )
            if selected_sequential_gate is not None:
                sequential_plan = selected_sequential_gate.declare_family(
                    display_name,
                    declaration,
                    alpha=float(sequential_declaration.get("alpha", 0.05)),
                    max_tests=sequential_declaration.get("max_tests", 100),
                )
            else:
                declared_ledger = GlobalResearchLedger(self.global_ledger_path)
                try:
                    sequential_plan = SequentialValidationGate(
                        declared_ledger,
                    ).declare_family(
                        display_name,
                        declaration,
                        alpha=float(sequential_declaration.get("alpha", 0.05)),
                        max_tests=sequential_declaration.get("max_tests", 100),
                    )
                finally:
                    declared_ledger.close()
        if not 0.1 <= validation_ratio <= 0.5:
            raise ValueError("validation_ratio must be between 0.1 and 0.5")
        if not 0.0 < fdr_alpha < 1.0 or cv_folds < 2:
            raise ValueError("FDR alpha and at least two CV folds are required")

        raw_panel, raw_returns = _validate_inputs(panel, forward_returns, as_of)
        evidence_context: EvidenceResearchContext | None = None
        if evidence_store is not None:
            from quant.evidence.context import build_research_context

            evidence_context = build_research_context(
                evidence_store, as_of=as_of,
            )
            market_context = evidence_context.market_context
            if existing_factors is None:
                existing_factors = []
        data_fingerprint = hashlib.sha256(json.dumps({
            "panel": panel_fingerprint(raw_panel),
            "forward_returns": frame_fingerprint(raw_returns),
        }, sort_keys=True).encode("utf-8")).hexdigest()
        run_id = str(run_id or uuid.uuid4().hex[:12])
        n_dates = len(raw_returns)
        n_holdout = int(n_dates * holdout_fraction)
        if holdout_fraction > 0 and (
            n_holdout < MIN_HOLDOUT_PERIODS + forward_days
            or n_dates - n_holdout < 45
        ):
            raise ValueError("Insufficient development or final-holdout periods")
        split = n_dates - n_holdout
        development_panel = _slice_panel(raw_panel, 0, split)
        development_returns = raw_returns.iloc[:split].copy()
        search_split = int(split * (1.0 - validation_ratio))
        if search_split < 30:
            raise ValueError("Insufficient search-window periods")
        search_boundary_purged_labels = min(forward_days, search_split)
        development_returns.iloc[
            search_split - search_boundary_purged_labels:search_split
        ] = float("nan")
        boundary_purged_labels = (
            min(forward_days, len(development_returns)) if n_holdout else 0
        )
        if boundary_purged_labels:
            development_returns.iloc[-boundary_purged_labels:] = float("nan")
        holdout_panel = _slice_panel(raw_panel, split) if n_holdout else None
        holdout_returns = raw_returns.iloc[split:].copy() if n_holdout else None
        holdout_id = (
            hashlib.sha256(
                f"{data_fingerprint}:{holdout_fraction}".encode()
            ).hexdigest()
            if n_holdout else None
        )
        search_panel = _slice_panel(development_panel, 0, search_split)
        search_returns = development_returns.iloc[:search_split].copy()

        manifest_path, record_path = self._reserve_run_artifacts(run_id)
        hypothesis_validator = getattr(proposer, "hypothesis_validator", None)
        if evidence_context is not None:
            hypothesis_validator = HypothesisValidator(
                evidence_store=evidence_store,
                evidence_snapshot=evidence_context.snapshot,
                allowed_universes=getattr(
                    hypothesis_validator, "allowed_universes", None,
                ),
                allowed_regimes=getattr(
                    hypothesis_validator, "allowed_regimes", None,
                ),
                allowed_features=getattr(
                    hypothesis_validator, "allowed_features", None,
                ),
                global_ledger=selected_global_ledger,
            )
        results = run_advanced_factor_mining(
            search_panel,
            search_returns,
            methods=selected_methods,
            save_results=False,
            distributed_backend=distributed_backend,
            n_workers=n_workers,
            apply_fdr=False,
            fdr_alpha=fdr_alpha,
            purged_cv=False,
            cv_folds=cv_folds,
            gp_seed_expressions=gp_seed_expressions,
            proposer=proposer,
            proposal_config=proposal_config,
            seed=seed,
            method_configs=method_configs,
            existing_factors=existing_factors,
            market_context=market_context,
            hypothesis_validator=hypothesis_validator,
        )
        candidates = list(results.get("factors") or [])
        results.setdefault("warnings", [])
        ledger = results.get("trial_ledger") or {}
        original_trial_statuses = {
            str(trial.get("trial_id", "")): str(trial.get("status", "ok"))
            for trial in ledger.get("trials") or []
        }
        ledger_error = _ledger_structure_error(ledger, selected_methods)
        ledger_complete = ledger_error is None
        if ledger_complete:
            _recompute_trial_family(ledger, search_panel, search_returns)
        results["trial_ledger"] = ledger

        for candidate in candidates:
            candidate["research_run_id"] = run_id
            candidate["validation_error"] = None
            candidate.pop("sequential_validation", None)
            if ledger_complete:
                _bind_candidate_trial(candidate, ledger["trials"])
            else:
                candidate["trial_id"] = None
                candidate["trial_binding_error"] = None
            candidate["candidate_id"] = _candidate_id(candidate)
            try:
                factor = _materialize_candidate(
                    candidate, development_panel, development_returns,
                    reuse_panel=False,
                )
                candidate["factor_panel"] = factor
                candidate["validation"] = evaluate_panel_validation(
                    factor,
                    development_returns,
                    validation_ratio=validation_ratio,
                    cv_folds=cv_folds,
                    forward_days=forward_days,
                )
                candidate["diagnostics"] = {
                    **dict(candidate.get("diagnostics") or {}),
                    "p_value": candidate["validation"]["oos"]["p_value"],
                }
            except Exception as exc:
                candidate["factor_panel"] = None
                candidate["validation"] = {}
                candidate["validation_error"] = str(exc)
                candidate["diagnostics"] = {
                    **dict(candidate.get("diagnostics") or {}), "p_value": 1.0,
                }
            hypothesis_payload = candidate.get("hypothesis_spec")
            if isinstance(hypothesis_payload, Mapping):
                try:
                    hypothesis = HypothesisSpec.from_validated_dict(
                        hypothesis_payload,
                    )
                    verdict = evaluate_falsification(
                        hypothesis,
                        candidate["validation"],
                    )
                except (TypeError, ValueError, KeyError) as exc:
                    candidate["hypothesis_verdict"] = {
                        "status": "inconclusive",
                        "error": str(exc),
                    }
                else:
                    candidate["hypothesis_verdict"] = verdict.to_dict()

        if candidates and ledger_complete:
            results["fdr"] = _apply_trial_family_fdr(
                candidates, ledger, fdr_alpha,
            )
        elif candidates:
            for candidate in candidates:
                candidate["fdr_rejected"] = False
            results["fdr"] = {
                "error": "incomplete_trial_ledger",
                "detail": ledger_error,
                "incomplete_methods": list(ledger.get("incomplete_methods", [])),
            }

        pre_holdout_blocks: dict[str, list[str]] = {}
        for candidate in candidates:
            blocks: list[str] = []
            validation = candidate.get("validation") or {}
            if candidate.get("validation_error"):
                blocks.append("validation_error")
            if not ledger_complete:
                blocks.append("incomplete_trial_ledger")
            if candidate.get("trial_binding_error"):
                blocks.append(str(candidate["trial_binding_error"]))
            hypothesis_verdict = candidate.get("hypothesis_verdict") or {}
            if hypothesis_verdict.get("status") == "falsified":
                blocks.append("hypothesis_falsified")
            elif hypothesis_verdict.get("status") == "inconclusive":
                blocks.append("hypothesis_inconclusive")
            if not candidate.get("fdr_rejected"):
                blocks.append("fdr_not_rejected")
            if validation:
                in_sample = validation.get("is") or {}
                oos = validation.get("oos") or {}
                if int(in_sample.get("n_periods", 0)) < MIN_VALIDATION_PERIODS:
                    blocks.append("is_periods_insufficient")
                if (
                    oos.get("status") != "ok"
                    or int(oos.get("n_periods", 0)) < MIN_VALIDATION_PERIODS
                ):
                    blocks.append("oos_periods_insufficient")
                if oos["icir"] < min_oos_icir:
                    blocks.append("oos_icir_below_threshold")
                purged = validation["purged_cv"]
                if not purged.get("n_folds"):
                    blocks.append("purged_cv_unavailable")
                elif float(purged.get("mean_test_icir", 0.0)) < min_cv_icir:
                    blocks.append("purged_cv_icir_below_threshold")
            pre_holdout_blocks[str(candidate["candidate_id"])] = blocks
            candidate["promotion_blocks"] = list(blocks)

        if sequential_enabled and sequential_plan is None:
            results["sequential_validation"] = {
                "status": "declaration_required",
                "n_decisions": 0,
            }
        if (
            selected_global_ledger is not None
            or flag("research.global_ledger")
            or sequential_enabled
        ):
            owned_ledger = selected_global_ledger is None
            research_ledger = selected_global_ledger or GlobalResearchLedger(
                self.global_ledger_path
            )
            global_source_ledger = ledger
            if not ledger_complete and ledger.get("trials"):
                global_source_ledger = deepcopy(ledger)
                _recompute_trial_family(
                    global_source_ledger, search_panel, search_returns
                )
            metadata = dict(snapshot_metadata or {})
            evidence_snapshot_id = metadata.get(
                "evidence_snapshot_id", metadata.get("snapshot_id")
            )
            if evidence_context is not None:
                evidence_snapshot_id = (
                    evidence_context.snapshot.evidence_snapshot_id
                )
            try:
                receipt = research_ledger.ingest_trial_ledger(
                    _global_ledger_payload(
                        global_source_ledger, candidates, original_trial_statuses
                    ),
                    run_id=run_id,
                    data_fingerprint=data_fingerprint,
                    code_version=code_version(),
                    evidence_snapshot_id=evidence_snapshot_id,
                    validation_protocol={
                        "name": "panel_rank_ic",
                        "forward_days": forward_days,
                        "validation_ratio": validation_ratio,
                        "fdr_alpha": fdr_alpha,
                        "cv_folds": cv_folds,
                        "holdout_fraction": holdout_fraction,
                        "search_boundary_purged_labels": (
                            search_boundary_purged_labels
                        ),
                    },
                    family_declaration=(
                        sequential_plan["declaration"]
                        if sequential_plan is not None
                        else {
                            "methods": selected_methods,
                            "target": "forward_returns",
                            "forward_days": forward_days,
                        }
                    ),
                )
                results["global_ledger"] = {
                    **receipt,
                    "database": str(research_ledger.db_path),
                }
                if sequential_enabled and sequential_plan is not None:
                    active_gate = selected_sequential_gate or SequentialValidationGate(
                        research_ledger,
                    )
                    evaluation_by_trial = dict(zip(
                        (
                            str(trial.get("trial_id", ""))
                            for trial in global_source_ledger.get("trials") or []
                        ),
                        receipt["evaluation_ids"],
                        strict=True,
                    ))
                    for candidate in candidates:
                        blocks = pre_holdout_blocks[str(candidate["candidate_id"])]
                        if blocks or not holdout_id:
                            continue
                        evaluation_id = evaluation_by_trial.get(
                            str(candidate.get("trial_id") or ""),
                        )
                        if evaluation_id is None:
                            blocks.append("global_ledger_evaluation_missing")
                            continue
                        try:
                            decision = active_gate.evaluate(
                                evaluation_id=evaluation_id,
                                run_id=run_id,
                                p_value=candidate.get("search_p_value"),
                            )
                        except Exception as exc:
                            candidate["sequential_validation"] = {
                                "passed": False,
                                "status": "error",
                                "error": str(exc),
                            }
                            blocks.append("sequential_validation_error")
                        else:
                            candidate["sequential_validation"] = decision
                            if not decision["passed"]:
                                blocks.append("sequential_not_accepted")
                    sequential_replay = active_gate.replay(
                        sequential_plan["family_id"],
                    )
                    results["sequential_validation"] = {
                        "status": "evaluated",
                        "family_id": sequential_plan["family_id"],
                        "algorithm": ALGORITHM,
                        "n_decisions": sequential_replay["n_decisions"],
                        "alpha_spent": sequential_replay["alpha_spent"],
                        "decision_ids": [
                            item["decision_id"]
                            for item in sequential_replay["decisions"]
                        ],
                    }
            finally:
                if owned_ledger:
                    research_ledger.close()

        if holdout_id:
            for candidate in candidates:
                blocks = pre_holdout_blocks[str(candidate["candidate_id"])]
                if not blocks and (
                    candidate.get("sequential_validation") or {}
                ).get("passed") is not True:
                    blocks.append("sequential_validation_required")
        eligible_for_holdout = [
            candidate for candidate in candidates
            if holdout_id
            and not pre_holdout_blocks[str(candidate["candidate_id"])]
        ]

        holdout_meta: dict[str, Any] = {
            "holdout_id": holdout_id,
            "status": "not_requested" if not n_holdout else "no_eligible_candidate",
            "periods": n_holdout,
            "forward_days": forward_days,
            "search_boundary_purged_labels": search_boundary_purged_labels,
            "boundary_purged_labels": boundary_purged_labels,
        }
        if not holdout_id:
            for candidate in candidates:
                candidate["promotion_status"] = "research_only"
                candidate["promotion_blocks"] = [
                    *pre_holdout_blocks[str(candidate["candidate_id"])],
                    "holdout_disabled",
                ]
        elif (
            eligible_for_holdout
            and holdout_panel is not None
            and holdout_returns is not None
        ):
            eligible_object_ids = {
                id(candidate) for candidate in eligible_for_holdout
            }

            def evaluate_holdout() -> None:
                for candidate in eligible_for_holdout:
                    try:
                        factor = _materialize_candidate(
                            candidate, raw_panel, raw_returns,
                            reuse_panel=False,
                            start=split,
                        )
                        candidate["final_holdout"] = evaluate_final_panel_metrics(
                            factor, holdout_returns,
                        )
                    except Exception as exc:
                        candidate["final_holdout"] = {"error": str(exc)}

            state_path = self.run_dir / "holdouts" / f"{holdout_id}.json"
            FinalHoldoutGuard(state_path).evaluate_once(holdout_id, evaluate_holdout)
            holdout_meta["status"] = "evaluated"
            for candidate in candidates:
                blocks = list(pre_holdout_blocks[str(candidate["candidate_id"])])
                final = candidate.get("final_holdout")
                if id(candidate) in eligible_object_ids:
                    if not final or final.get("error"):
                        blocks.append("holdout_evaluation_failed")
                    elif int(final.get("n_periods", 0)) < MIN_HOLDOUT_PERIODS:
                        blocks.append("holdout_periods_insufficient")
                    elif float(final["icir"]) < min_holdout_icir:
                        blocks.append("holdout_icir_below_threshold")
                else:
                    blocks.append("not_eligible_for_holdout")
                candidate["promotion_blocks"] = blocks
                candidate["promotion_status"] = (
                    "research_only" if blocks else "simulation_eligible"
                )
        else:
            for candidate in candidates:
                candidate["promotion_status"] = "research_only"
                candidate["promotion_blocks"] = [
                    *pre_holdout_blocks[str(candidate["candidate_id"])],
                    "not_eligible_for_holdout",
                ]

        results["factors"] = candidates
        results["run_id"] = run_id
        results["validation_mode"] = "panel_rank_ic"
        if evidence_context is not None:
            results["evidence_snapshot"] = evidence_context.snapshot.to_dict()
            results["evidence_context"] = evidence_context.to_dict()
        provenance = dict(snapshot_metadata or {})
        if "data_fingerprint" in provenance:
            provenance["source_data_fingerprint"] = provenance.pop(
                "data_fingerprint"
            )
        if evidence_context is not None:
            provenance["evidence_snapshot"] = evidence_context.snapshot.to_dict()
            provenance["evidence_context_hash"] = evidence_context.context_hash
        results["data_provenance"] = {
            **provenance,
            "data_fingerprint": data_fingerprint,
            "search_periods": search_split,
            "development_periods": split,
            "holdout_periods": n_holdout,
        }
        results["final_holdout"] = holdout_meta
        results["active_candidates"] = []
        results["simulation_candidates"] = [
            candidate["candidate_id"] for candidate in candidates
            if candidate.get("promotion_status") == "simulation_eligible"
        ]

        storage_root = (
            Path(factor_root)
            if factor_root is not None
            else self.run_dir / "factor_store"
        )
        if save_results:
            saved, research_saved, failed, warnings = _persist_candidates(
                candidates,
                root=storage_root,
                run_id=run_id,
                data_fingerprint=data_fingerprint,
            )
            results["saved_count"] = saved
            results["research_saved_count"] = research_saved
            results["warnings"].extend(warnings)
            if failed:
                for candidate in candidates:
                    if candidate["candidate_id"] in failed:
                        candidate["promotion_status"] = "research_only"
                        candidate["promotion_blocks"].append("persistence_failed")
                results["simulation_candidates"] = [
                    item for item in results["simulation_candidates"]
                    if item not in failed
                ]
        else:
            results["saved_count"] = 0
            results["research_saved_count"] = 0

        manifest = build_manifest(
            "factor_research_runner",
            seed=seed,
            inputs={
                "data_fingerprint": data_fingerprint,
                "development_panel": panel_fingerprint(development_panel),
                "development_forward_returns": frame_fingerprint(development_returns),
                "search_panel": panel_fingerprint(search_panel),
                "search_forward_returns": frame_fingerprint(search_returns),
            },
            params={
                "methods": selected_methods,
                "method_configs": method_configs or {},
                **_proposal_replay_params(
                    proposer, proposal_config, results,
                ),
                "holdout_fraction": holdout_fraction,
                "forward_days": forward_days,
                "validation_ratio": validation_ratio,
                "fdr_alpha": fdr_alpha,
                "cv_folds": cv_folds,
                "min_oos_icir": min_oos_icir,
                "min_cv_icir": min_cv_icir,
                "min_holdout_icir": min_holdout_icir,
                "snapshot_metadata": dict(snapshot_metadata or {}),
                **({
                    "evidence_snapshot": evidence_context.snapshot.to_dict(),
                    "evidence_context": evidence_context.to_dict(),
                } if evidence_context is not None else {}),
                **({
                    "global_ledger": dict(results["global_ledger"]),
                } if "global_ledger" in results else {}),
                **({
                    "research_plan": sequential_declaration,
                } if research_plan is not None else {}),
                **({
                    "sequential_validation": dict(results["sequential_validation"]),
                } if "sequential_validation" in results else {}),
            },
            artifacts=[str(manifest_path), str(record_path)],
            run_id=run_id,
            fingerprint_exclude_params=tuple(
                key for key in ("global_ledger", "sequential_validation")
                if key in results
            ),
        )
        save_manifest(manifest, manifest_path)
        results["run_manifest"] = {
            "path": str(manifest_path),
            "run_id": run_id,
            "fingerprint": manifest.fingerprint,
            "hypothesis_identities": [
                {"hypothesis_id": left, "hypothesis_version": right}
                for left, right in sorted({
                    (
                        str(spec["hypothesis_id"]),
                        str(spec["hypothesis_version"]),
                    )
                    for spec in manifest.params.get("hypotheses") or []
                })
            ],
        }
        run_record = {
            "schema_version": 1,
            "status": "complete",
            "component": "factor_research_runner",
            "run_id": run_id,
            "replay": {
                "seed": seed,
                "inputs": manifest.inputs,
                "params": manifest.params,
            },
            "data_provenance": results["data_provenance"],
            "proposal_hypotheses": list(
                results.get("proposal_hypotheses") or []
            ),
            "trial_ledger": ledger,
            "fdr": results.get("fdr"),
            "final_holdout": holdout_meta,
            "candidates": [
                _candidate_run_record(candidate) for candidate in candidates
            ],
            "active_candidates": results["active_candidates"],
            "simulation_candidates": results["simulation_candidates"],
            "saved_count": results["saved_count"],
            "research_saved_count": results["research_saved_count"],
            "warnings": results["warnings"],
            "run_manifest": results["run_manifest"],
        }
        if "global_ledger" in results:
            run_record["global_ledger"] = results["global_ledger"]
        if "sequential_validation" in results:
            run_record["sequential_validation"] = results["sequential_validation"]
        run_record["integrity"] = {
            "algorithm": "sha256",
            "digest": _run_record_digest(run_record),
        }
        record_path.write_text(
            json.dumps(run_record, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        results["run_record"] = {"path": str(record_path), "run_id": run_id}
        return results  # type: ignore[no-any-return]


__all__ = ["FactorResearchRunner", "RAW_PANEL_FIELDS"]
