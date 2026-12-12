"""Run Task 2C against one verified immutable snapshot without network access."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.http_factor_post_routes import FactorPostRouteMixin  # noqa: E402
from quant.common.reproducibility import load_manifest  # noqa: E402
from quant.data import snapshot as snapshot_module  # noqa: E402
from quant.factors.mining import FactorResearchRunner  # noqa: E402
from scripts.smoke_factor_mining_snapshot import SYMBOLS, create_snapshot  # noqa: E402

METHODS = ["gp", "bayes", "mcts", "greedy"]
METHOD_CONFIGS = {
    "gp": {
        "population_size": 4,
        "generations": 1,
        "tournament_size": 2,
        "elitism": 1,
        "max_depth": 2,
        "apply_correction": False,
    },
    "bayes": {"n_trials": 2},
    "mcts": {"max_iterations": 2},
    "greedy": {
        "max_factors": 1,
        "min_icir": 0.1,
        "window_step": 20,
        "persist_results": False,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit("output-dir must be empty so runs cannot be overwritten")

    as_of = create_snapshot(output)
    snapshot_module.DEFAULT_SNAPSHOT_ROOT = output / "snapshots"
    request = {
        "symbols": list(SYMBOLS),
        "snapshot_id": "SNAP-MINING-HTTP-V1",
        "as_of": as_of,
        "universe_id": "ADVANCED-RESEARCH-SMOKE-V1",
        "days": 120,
        "forward_days": 1,
    }
    panel, forward_returns, error = FactorPostRouteMixin._load_snapshot_mining_panel(
        request
    )
    if error is not None:
        raise RuntimeError(f"snapshot panel construction failed: {error}")

    run_id = "advanced-snapshot-repro-17"
    research_started = time.perf_counter()
    result = FactorResearchRunner(run_dir=output / "research").run(
        panel,
        forward_returns,
        methods=METHODS,
        method_configs=METHOD_CONFIGS,
        gp_seed_expressions=["close", "ts_mean(close, 2)"],
        holdout_fraction=0.2,
        forward_days=request["forward_days"],
        cv_folds=3,
        seed=17,
        save_results=True,
        factor_root=output / "factor_store",
        run_id=run_id,
        as_of=as_of,
        snapshot_metadata=request["data_provenance"],
    )
    research_elapsed_seconds = time.perf_counter() - research_started

    ledger = result["trial_ledger"]
    if ledger.get("coverage_status") != "complete":
        raise RuntimeError(f"incomplete method ledger: {ledger}")
    candidate_methods = {factor["method"] for factor in result["factors"]}
    if candidate_methods != set(METHODS):
        raise RuntimeError(f"missing method candidates: {candidate_methods}")
    for factor in result["factors"]:
        validation = factor.get("validation") or {}
        if validation.get("metric") != "panel_rank_ic":
            raise RuntimeError(f"invalid validation contract: {factor}")
        if not all(key in validation for key in ("is", "oos", "purged_cv")):
            raise RuntimeError(f"incomplete candidate validation: {factor}")
        if validation.get("turnover_objective") != "minimize":
            raise RuntimeError(f"invalid turnover objective: {factor}")

    record_path = Path(result["run_record"]["path"])
    record = json.loads(record_path.read_text(encoding="utf-8"))
    manifest = load_manifest(result["run_manifest"]["path"])
    if manifest.fingerprint != result["run_manifest"]["fingerprint"]:
        raise RuntimeError("run manifest fingerprint changed after persistence")
    if record["run_id"] != run_id or len(record["candidates"]) != len(
        result["factors"]
    ):
        raise RuntimeError("run record does not match the in-memory result")
    if record["replay"]["params"]["method_configs"] != METHOD_CONFIGS:
        raise RuntimeError("run record does not preserve search budgets")
    if record["replay"]["params"]["gp_seed_expressions"] != [
        "close",
        "ts_mean(close, 2)",
    ]:
        raise RuntimeError("run record does not preserve resolved GP seeds")
    source_fingerprint = request["data_provenance"]["data_fingerprint"]
    if record["data_provenance"].get("source_data_fingerprint") != (source_fingerprint):
        raise RuntimeError("snapshot provenance was not preserved")
    holdout_state = (
        output
        / "research"
        / "holdouts"
        / f"{result['final_holdout']['holdout_id']}.json"
    )
    holdout_existed = holdout_state.exists()
    holdout_before_replay = holdout_state.read_bytes() if holdout_existed else None
    replayed = FactorResearchRunner(run_dir=output / "research").replay(run_id)
    if replayed["replay_status"] != "read_only_verified":
        raise RuntimeError("run record did not pass read-only replay verification")
    if replayed["integrity_status"] != "sha256_verified":
        raise RuntimeError("run record did not pass SHA256 integrity verification")
    if replayed["candidates"] != record["candidates"]:
        raise RuntimeError("read-only replay changed candidate metrics")
    if holdout_state.exists() != holdout_existed or (
        holdout_existed and holdout_state.read_bytes() != holdout_before_replay
    ):
        raise RuntimeError("read-only replay modified the final-holdout guard")

    summary = {
        "ok": True,
        "run_id": run_id,
        "snapshot_id": request["snapshot_id"],
        "snapshot_checksum": request["data_provenance"]["snapshot_checksum"],
        "source_data_fingerprint": source_fingerprint,
        "research_data_fingerprint": result["data_provenance"]["data_fingerprint"],
        "methods": METHODS,
        "method_configs": METHOD_CONFIGS,
        "candidate_count": len(record["candidates"]),
        "candidate_methods": sorted(candidate_methods),
        "trial_count": ledger["n_trials"],
        "evaluation_count": ledger["n_evaluations"],
        "research_elapsed_seconds": round(research_elapsed_seconds, 6),
        "simulation_candidates": result["simulation_candidates"],
        "active_candidates": result["active_candidates"],
        "saved_count": result["saved_count"],
        "research_saved_count": result["research_saved_count"],
        "run_manifest": str(output / "research" / f"{run_id}.json"),
        "run_record": str(record_path),
        "replay_status": replayed["replay_status"],
        "integrity_status": replayed["integrity_status"],
        "holdout_status": result["final_holdout"]["status"],
        "external_market_data": False,
        "external_network": False,
    }
    summary_path = output / "smoke_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
