"""High-level Pipeline for Advanced Factor Mining."""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quant.data.factor_store import store_factor

from .ensemble import EnsembleFactorMiner
from .llm_proposer import (
    FactorProposal,
    FactorProposer,
    ProposalConfig,
    dedupe_proposals,
    deterministic_mutation_proposals,
    screen_proposals,
    validate_proposal,
)
from .purged_cv import purged_kfold_cv_score
from .statistical_corrections import apply_multiple_testing_correction
from .unified_evaluator import UnifiedEvaluator

if TYPE_CHECKING:
    import pandas as pd

    from quant.research.hypothesis import HypothesisValidator

log = logging.getLogger(__name__)


def _auto_propose_enabled() -> bool:
    """Feature flag ``mining.auto_propose_seeds`` (default: enabled)."""
    try:
        from quant.config.feature_flags import flag

        return bool(flag("mining.auto_propose_seeds"))
    except Exception:  # config layer must never break the pipeline
        return True


def _structured_hypothesis_enabled() -> bool:
    """Feature flag ``research.structured_hypothesis`` (default: disabled)."""
    try:
        from quant.config.feature_flags import flag

        return bool(flag("research.structured_hypothesis"))
    except Exception:
        return False


def _resolve_seed_expressions(
    gp_seed_expressions: list[str] | None,
    panel: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    methods: list[str],
    proposer: FactorProposer | None,
    proposal_config: ProposalConfig | None,
    results: dict[str, Any],
    existing_factors: Iterable[Any] | None = None,
    market_context: str | None = None,
    hypothesis_validator: HypothesisValidator | None = None,
) -> list[str]:
    """Return explicit seeds, or propose + screen them when configured."""
    autonomous = existing_factors is not None
    library = list(existing_factors or [])
    results["autonomous_context"] = {
        "existing_factors": json.loads(json.dumps(library, default=str)),
        "market_context": market_context,
        "deterministic_mutations": autonomous,
    }
    seed_expressions = list(gp_seed_expressions or [])
    if not (
        not seed_expressions
        and "gp" in methods
        and (autonomous or proposer is not None or proposal_config is not None)
        and _auto_propose_enabled()
    ):
        return seed_expressions

    # An explicit proposal_config wins over the proposer's own config so
    # screening thresholds cannot silently disagree with the caller.
    cfg = proposal_config or getattr(proposer, "config", None) or ProposalConfig()
    engine = proposer or FactorProposer(cfg)
    validator = hypothesis_validator or getattr(
        engine, "hypothesis_validator", None,
    )
    require_hypothesis = (
        _structured_hypothesis_enabled()
        or validator is not None
    )
    mutations = deterministic_mutation_proposals(library) if autonomous else []
    if autonomous:
        try:
            proposal_kwargs: dict[str, Any] = {
                "existing_factors": library,
                "market_context": market_context,
                "use_fallback": False,
            }
            if validator is not None:
                proposal_kwargs["hypothesis_validator"] = validator
            if require_hypothesis:
                proposal_kwargs["require_hypothesis"] = True
            llm_proposals = engine.propose(**proposal_kwargs)
        except Exception:
            llm_proposals = []
        proposals = dedupe_proposals([*mutations, *llm_proposals])
    elif market_context is None:
        # Legacy injected proposers may expose only a no-argument method.
        proposals = engine.propose()
    else:
        proposal_kwargs = {
            "existing_factors": library,
            "market_context": market_context,
        }
        if validator is not None:
            proposal_kwargs["hypothesis_validator"] = validator
        if require_hypothesis:
            proposal_kwargs["require_hypothesis"] = True
        proposals = engine.propose(**proposal_kwargs)
    if require_hypothesis:
        proposals = [
            validate_proposal(
                proposal,
                cfg,
                hypothesis_validator=validator,
                require_hypothesis=require_hypothesis,
            )
            for proposal in proposals
        ]
    evaluation_audit: list[FactorProposal] = []
    screened = screen_proposals(
        proposals,
        UnifiedEvaluator(panel, forward_returns),
        min_icir=cfg.min_icir,
        correlation_threshold=cfg.max_pair_correlation,
        evaluation_audit=evaluation_audit,
    )
    evaluated = evaluation_audit or [
        proposal for proposal in proposals if proposal.accepted
    ]
    results["proposal_hypotheses"] = [
        proposal.to_dict() for proposal in evaluated
    ]
    results["hypothesis_drafts"] = [
        proposal.to_dict() for proposal in proposals
        if not proposal.accepted and (
            proposal.hypothesis_spec is not None
            or proposal.error == "structured_hypothesis_required"
        )
    ]
    results["hypothesis_identities"] = [
        {
            "hypothesis_id": proposal.hypothesis_spec.hypothesis_id,
            "hypothesis_version": proposal.hypothesis_spec.hypothesis_version,
        }
        for proposal in evaluated
        if proposal.hypothesis_spec is not None
        and proposal.hypothesis_spec.status == "ready"
    ]
    results["proposal_screened"] = [proposal.to_dict() for proposal in screened]
    seed_expressions = [
        (p.canonical or p.expression) if autonomous else p.expression
        for p in screened
    ][: cfg.max_seed]
    sources = {proposal.source for proposal in screened}
    results["gp_seed_source"] = (
        sources.pop() if len(sources) == 1
        else "mixed" if sources
        else proposals[0].source if proposals
        else None
    )
    fallback_used = engine.last_error is not None
    results["proposal_fallback"] = {
        "used": fallback_used,
        "strategy": (
            "deterministic_mutation" if autonomous
            else "deterministic_template" if fallback_used
            else "none"
        ),
        "reason": engine.last_error,
    }
    if engine.last_error:
        results["warnings"].append(f"LLM proposals unavailable: {engine.last_error}")
    return seed_expressions


def _apply_fdr_correction(
    best_factors: list[dict[str, Any]],
    fdr_alpha: float,
    n_trials: int | None = None,
) -> dict[str, Any] | None:
    """Benjamini-Hochberg FDR over the full declared candidate family."""
    p_values: list[float] = []
    for f in best_factors:
        p_val = f.get("diagnostics", {}).get("p_value", 1.0)
        p_values.append(float(p_val) if isinstance(p_val, (int, float)) else 1.0)
    family_size = max(len(p_values), int(n_trials or 0))
    p_values.extend([1.0] * (family_size - len(p_values)))
    rejected, threshold = apply_multiple_testing_correction(
        p_values, method="fdr_bh", alpha=fdr_alpha
    )
    for i, f in enumerate(best_factors):
        f["fdr_rejected"] = rejected[i] if i < len(rejected) else False
    return {
        "alpha": fdr_alpha,
        "threshold": threshold,
        "rejected_count": sum(rejected),
        "n_tests": family_size,
        "trial_family": "advanced_mining",
    }


def _apply_purged_cv(
    best_factors: list[dict[str, Any]],
    forward_returns: pd.DataFrame,
    cv_folds: int,
) -> None:
    """Attach purged K-fold CV scores to every candidate with a panel."""
    for f in best_factors:
        fp = f.get("factor_panel")
        if fp is not None:
            f["purged_cv"] = purged_kfold_cv_score(
                fp,
                forward_returns,
                n_splits=cv_folds,
                purge_ratio=0.1,
                embargo_ratio=0.01,
            )


def _slugify_expression(expression: str) -> str:
    """Turn an expression into a filesystem-safe factor name."""
    return (
        expression.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("+", "p")
        .replace("-", "m")
        .replace("*", "x")
        .replace("/", "d")[:100]
    )


def _persist_best_factors(
    best_factors: list[dict[str, Any]], root: Path | str | None
) -> int:
    """Store each candidate with provenance metadata; return the saved count."""
    saved_count = 0
    for f in best_factors:
        if f.get("fdr_rejected") is False:
            continue
        fp = f.get("factor_panel")
        if fp is None:
            continue
        try:
            meta = {
                "formula": f.get("formula", ""),
                "formula_latex": f.get("formula", ""),
                "code": f"# Generated by {f['method']}\n# Expression: {f['expression']}",
                "method": f["method"],
                "metrics": f.get("diagnostics", {}),
                "score": f.get("score", 0.0),
                "effectiveness": "research_only",
                "research_only": True,
                "promotion_status": "research_only",
                "fdr_rejected": f.get("fdr_rejected", False),
                "purged_cv": f.get("purged_cv", {}),
            }
            store_factor(
                "research_advanced",
                _slugify_expression(f["expression"]),
                fp,
                meta=meta,
                root=root,
            )
            saved_count += 1
        except Exception as e:
            log.warning("Failed to save factor %s: %s", f.get("expression"), e)
    return saved_count


def _empty_results(methods: list[str]) -> dict[str, Any]:
    return {
        "ok": True,
        "methods_run": methods,
        "factors": [],
        "statistics": {},
        "warnings": [],
        "gp_seed_expressions": [],
        "gp_seed_source": None,
    }


def _run_ensemble(
    panel: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    methods: list[str],
    n_workers: int,
    distributed_backend: str | None,
    seed_expressions: list[str],
    method_configs: dict[str, dict[str, Any]] | None = None,
    seed: int | None = None,
) -> EnsembleFactorMiner:
    """Build the ensemble with its per-method budgets and run every method."""
    configs = method_configs or {}
    gp_config = {
        "population_size": 50,
        "generations": 15,
        **configs.get("gp", {}),
        **({"seed_expressions": seed_expressions} if seed_expressions else {}),
    }
    if seed is not None:
        gp_config.setdefault("random_seed", seed)
    bayes_config = {"n_trials": 50, **configs.get("bayes", {})}
    mcts_config = {"max_iterations": 200, **configs.get("mcts", {})}
    if seed is not None:
        bayes_config.setdefault("seed", seed + 1)
        mcts_config.setdefault("seed", seed + 2)
    ensemble = EnsembleFactorMiner(
        panel=panel,
        forward_returns=forward_returns,
        methods=methods,
        n_workers=n_workers,
        distributed_backend=distributed_backend,
    )
    ensemble.run_all(
        gp=gp_config,
        bayes=bayes_config,
        mcts=mcts_config,
        greedy={
            "max_factors": 10,
            "min_icir": 0.1,
            "persist_results": False,
            **configs.get("greedy", {}),
        },
    )
    return ensemble


def _record_factor_scan(forward_returns: pd.DataFrame) -> None:
    """Best-effort scan metric; monitoring must never break mining."""
    try:
        from quant.common.monitoring import record_factor_scan

        rows = int(len(forward_returns) * len(forward_returns.columns))
        record_factor_scan("advanced_mining", rows)
    except Exception:
        pass


def _build_statistics(
    best_factors: list[dict[str, Any]],
    methods: list[str],
    apply_fdr: bool,
    purged_cv: bool,
    trial_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_trials = int((trial_ledger or {}).get("n_trials", 0) or 0)
    coverage_status = (trial_ledger or {}).get(
        "coverage_status", "complete"
    )
    count_complete = coverage_status == "complete"
    return {
        "total_candidates": (
            n_trials or len(best_factors) if count_complete else None
        ),
        "returned_candidates": len(best_factors),
        "n_trials": n_trials,
        "n_evaluations": int((trial_ledger or {}).get("n_evaluations", 0) or 0),
        "trial_count_status": coverage_status,
        "incomplete_trial_methods": list(
            (trial_ledger or {}).get("incomplete_methods", [])
        ),
        "methods_used": methods,
        "best_score": max((f["score"] for f in best_factors), default=0.0),
        "fdr_applied": apply_fdr,
        "purged_cv_applied": purged_cv,
    }


def _manifest_hypotheses(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Return unique ready hypothesis specifications in deterministic order."""
    hypotheses: dict[str, dict[str, Any]] = {}
    for proposal in results.get("proposal_hypotheses") or []:
        spec = proposal.get("hypothesis_spec")
        if not isinstance(spec, dict) or spec.get("status") != "ready":
            continue
        hypotheses[str(spec["content_hash"])] = dict(spec)
    return [
        hypotheses[key] for key in sorted(hypotheses)
    ]


def _manifest_hypothesis_identities(
    hypotheses: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    return sorted({
        (
            str(spec["hypothesis_id"]),
            str(spec["hypothesis_version"]),
        )
        for spec in hypotheses
    })


def _write_run_manifest(
    results: dict[str, Any],
    *,
    panel: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    methods: list[str],
    seed_expressions: list[str],
    seed: int | None,
    path: str | Path,
    proposer: FactorProposer | None,
    proposal_config: ProposalConfig | None,
) -> None:
    """Persist a reproducibility manifest for this mining run (plan 4.4)."""
    try:
        from quant.common.reproducibility import (
            build_manifest,
            frame_fingerprint,
            panel_fingerprint,
            save_manifest,
        )
    except Exception:  # pragma: no cover - reproducibility is optional
        return

    cfg = proposal_config or getattr(proposer, "config", None)
    autonomous_context = dict(results.get("autonomous_context") or {})
    if not autonomous_context.get("deterministic_mutations"):
        autonomous_context = {}
    hypotheses = _manifest_hypotheses(results)
    identities = _manifest_hypothesis_identities(hypotheses)
    manifest = build_manifest(
        "advanced_mining",
        seed=seed,
        inputs={
            "panel": panel_fingerprint(panel),
            "forward_returns": frame_fingerprint(forward_returns),
        },
        params={
            "methods": list(methods),
            "gp_seed_expressions": list(seed_expressions),
            "gp_seed_source": results.get("gp_seed_source"),
            **autonomous_context,
            **({"hypotheses": hypotheses} if hypotheses else {}),
            **({
                "hypothesis_drafts": list(results["hypothesis_drafts"])
            } if results.get("hypothesis_drafts") else {}),
        },
        model=str(getattr(cfg, "model", "")) if cfg is not None else "",
        artifacts=[str(path)],
    )
    saved = save_manifest(manifest, path)
    results["run_manifest"] = {
        "path": str(saved),
        "run_id": manifest.run_id,
        "fingerprint": manifest.fingerprint,
        "seed": manifest.seed,
        "hypothesis_identities": [
            {"hypothesis_id": left, "hypothesis_version": right}
            for left, right in identities
        ],
    }


def _apply_seed(seed: int | None) -> None:
    """Best-effort global seeding so GP/LLM-fallback randomness repeats."""
    if seed is None:
        return
    try:
        from quant.common.reproducibility import set_global_seed

        set_global_seed(seed)
    except Exception:  # pragma: no cover - seeding is best-effort
        pass


def _execute_mining(
    results: dict[str, Any],
    panel: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    methods: list[str],
    n_workers: int,
    distributed_backend: str | None,
    gp_seed_expressions: list[str] | None,
    proposer: FactorProposer | None,
    proposal_config: ProposalConfig | None,
    seed: int | None,
    method_configs: dict[str, dict[str, Any]] | None = None,
    existing_factors: Iterable[Any] | None = None,
    market_context: str | None = None,
    hypothesis_validator: HypothesisValidator | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Seed the run, resolve GP seeds, run the ensemble, return the best factors."""
    _apply_seed(seed)
    seed_expressions = _resolve_seed_expressions(
        gp_seed_expressions, panel, forward_returns, methods,
        proposer, proposal_config, results, existing_factors, market_context,
        hypothesis_validator,
    )
    results["gp_seed_expressions"] = seed_expressions
    ensemble = _run_ensemble(
        panel, forward_returns, methods, n_workers, distributed_backend,
        seed_expressions, method_configs, seed,
    )
    results["methods_results"] = ensemble.results
    results["trial_ledger"] = _merge_proposal_hypotheses(
        _collect_trial_ledger(ensemble.results),
        list(results.get("proposal_hypotheses") or []),
    )
    return seed_expressions, ensemble.get_best_factors(top_k=20)


def _collect_trial_ledger(method_results: dict[str, Any]) -> dict[str, Any]:
    """Combine actual method trials without truncating to returned winners."""
    from quant.common.reproducibility import TrialLedger

    combined = TrialLedger("advanced_mining")
    incomplete_methods: list[str] = []
    for method, result in method_results.items():
        payload = None
        if isinstance(result, dict):
            payload = result.get("trial_ledger")
        else:
            payload = getattr(result, "trial_ledger", None)
        if isinstance(payload, dict) and "trials" in payload:
            for item in payload.get("trials", []):
                for _ in range(int(item.get("evaluation_count", 1))):
                    parameters = dict(item.get("parameters", {}))
                    parameters.pop("method", None)
                    parameters.pop("validation_ratio", None)
                    canonical, ast_hash = _canonical_trial_identity(
                        str(item.get("expression", "")), parameters,
                    )
                    combined.record(
                        item.get("expression", ""),
                        parameters,
                        source=method,
                        p_value=item.get("p_value"),
                        status=item.get("status", "ok"),
                        canonical=canonical,
                        ast_hash=ast_hash,
                        hypothesis_id=item.get("hypothesis_id"),
                        hypothesis_version=item.get("hypothesis_version"),
                        hypothesis_spec=item.get("hypothesis_spec"),
                    )
            continue
        if (
            method == "greedy"
            and isinstance(result, dict)
            and "evaluated" in result
        ):
            for item in result.get("evaluated", []):
                metrics = item.get("metrics") or {}
                canonical, ast_hash = _canonical_trial_identity(
                    str(item.get("name", "")), {"method": "greedy"},
                )
                combined.record(
                    item.get("name", ""),
                    {"method": "greedy"},
                    source="greedy",
                    p_value=metrics.get("p_value"),
                    canonical=canonical,
                    ast_hash=ast_hash,
                )
            continue
        incomplete_methods.append(method)
    trial_ledger_payload: dict[str, Any] = combined.to_dict()
    trial_ledger_payload["coverage_status"] = (
        "complete" if not incomplete_methods else "incomplete"
    )
    trial_ledger_payload["incomplete_methods"] = incomplete_methods
    return trial_ledger_payload


def _canonical_trial_identity(
    expression: str,
    parameters: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Resolve shared AST identity without rejecting legacy trial names."""
    from quant.factors.mining.canonical import normalize_expression

    candidate = str(parameters.get("ast_expression") or expression)
    try:
        normalized = normalize_expression(candidate)
    except (ValueError, SyntaxError, RecursionError):
        return None, None
    return normalized.canonical, normalized.ast_hash


def _merge_proposal_hypotheses(
    ledger: dict[str, Any], hypotheses: list[dict[str, Any]],
) -> dict[str, Any]:
    """Include every evaluated LLM/fallback hypothesis in the testing family."""
    if not hypotheses:
        return ledger
    from quant.common.reproducibility import TrialLedger

    combined = TrialLedger.from_dict(ledger)
    for hypothesis in hypotheses:
        expression = str(hypothesis.get("expression", ""))
        canonical, ast_hash = _canonical_trial_identity(
            str(hypothesis.get("canonical") or expression), {},
        )
        combined.record(
            expression,
            {},
            source=str(hypothesis.get("source") or "llm"),
            status="error" if hypothesis.get("error") else "ok",
            canonical=canonical,
            ast_hash=ast_hash,
            hypothesis_id=hypothesis.get("hypothesis_id"),
            hypothesis_version=hypothesis.get("hypothesis_version"),
            hypothesis_spec=hypothesis.get("hypothesis_spec"),
        )
    payload: dict[str, Any] = combined.to_dict()
    payload["coverage_status"] = ledger.get("coverage_status", "incomplete")
    payload["incomplete_methods"] = list(ledger.get("incomplete_methods", []))
    return payload


def _postprocess_candidates(
    results: dict[str, Any],
    best_factors: list[dict[str, Any]],
    forward_returns: pd.DataFrame,
    methods: list[str],
    *,
    apply_fdr: bool,
    fdr_alpha: float,
    purged_cv: bool,
    cv_folds: int,
    save_results: bool,
    root: Path | str | None,
) -> None:
    """FDR correction, purged CV, persistence, scan metric and summary statistics."""
    trial_ledger = results.get("trial_ledger") or {}
    if apply_fdr and best_factors:
        if trial_ledger.get("coverage_status") == "incomplete":
            for factor in best_factors:
                factor["fdr_rejected"] = False
            results["fdr"] = {
                "error": "incomplete_trial_ledger",
                "n_tests": int(trial_ledger.get("n_trials", 0) or 0),
                "incomplete_methods": list(
                    trial_ledger.get("incomplete_methods", [])
                ),
            }
        else:
            results["fdr"] = _apply_fdr_correction(
                best_factors, fdr_alpha, n_trials=trial_ledger.get("n_trials")
            )
    if purged_cv and best_factors:
        _apply_purged_cv(best_factors, forward_returns, cv_folds)
    if save_results and best_factors:
        results["saved_count"] = _persist_best_factors(best_factors, root)
    results["factors"] = best_factors
    _record_factor_scan(forward_returns)
    results["statistics"] = _build_statistics(
        best_factors, methods, apply_fdr, purged_cv, trial_ledger=trial_ledger
    )


def run_advanced_factor_mining(
    panel: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    methods: list[str] | None = None,
    save_results: bool = True,
    root: Path | str | None = None,
    distributed_backend: str | None = None,
    n_workers: int = 4,
    apply_fdr: bool = True,
    fdr_alpha: float = 0.1,
    purged_cv: bool = True,
    cv_folds: int = 5,
    gp_seed_expressions: list[str] | None = None,
    proposer: FactorProposer | None = None,
    proposal_config: ProposalConfig | None = None,
    seed: int | None = None,
    run_manifest_path: str | Path | None = None,
    method_configs: dict[str, dict[str, Any]] | None = None,
    existing_factors: Iterable[Any] | None = None,
    market_context: str | None = None,
    hypothesis_validator: HypothesisValidator | None = None,
) -> dict[str, Any]:
    """High-level pipeline for advanced factor mining.

    This is the main entry point for Phase 2 factor mining.

    Args:
        panel: Dict with 'close', 'volume', etc. DataFrames.
        forward_returns: Forward returns DataFrame.
        methods: List of methods to run.
        save_results: Whether to persist factors to store.
        root: Storage root path.
        distributed_backend: "ray" or "dask" for distributed evaluation.
        n_workers: Number of workers for distributed evaluation.
        apply_fdr: Whether to apply FDR correction.
        fdr_alpha: FDR alpha level.
        purged_cv: Whether to use Purged K-Fold CV.
        cv_folds: Number of CV folds.
        gp_seed_expressions: Rich-grammar expressions to seed the GP population
            (e.g. from :func:`llm_proposer.propose_and_seed` screening).
        proposer: Optional ``FactorProposer``; when given (or when
            ``proposal_config`` is set) seeds are proposed and screened
            automatically before the GP run.
        proposal_config: Proposal tuning used when ``proposer`` is omitted.
        seed: When set, seeds ``random``/``numpy``/``torch`` before the run so
            GP/LLM-fallback randomness is reproducible.
        run_manifest_path: When set, writes a run manifest (seed + input
            fingerprints + params) so the run can be verified later.
        existing_factors: Factor-library expressions/records. Supplying this
            argument enables deterministic mutations alongside LLM proposals.
        market_context: Untrusted research evidence summary for the proposer.

    Returns:
        Comprehensive results dictionary.
    """
    if methods is None:
        methods = ["gp", "bayes", "greedy"]
    results = _empty_results(methods)
    seed_expressions, best_factors = _execute_mining(
        results, panel, forward_returns, methods, n_workers, distributed_backend,
        gp_seed_expressions, proposer, proposal_config, seed,
        method_configs, existing_factors, market_context, hypothesis_validator,
    )
    _postprocess_candidates(
        results, best_factors, forward_returns, methods,
        apply_fdr=apply_fdr, fdr_alpha=fdr_alpha,
        purged_cv=purged_cv, cv_folds=cv_folds,
        save_results=save_results, root=root,
    )
    if run_manifest_path is not None:
        _write_run_manifest(
            results, panel=panel, forward_returns=forward_returns, methods=methods,
            seed_expressions=seed_expressions, seed=seed, path=run_manifest_path,
            proposer=proposer, proposal_config=proposal_config,
        )
    return results
