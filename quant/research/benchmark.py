"""Reproducible benchmarks for the research system, not production alpha."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
import time
import tracemalloc
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import psutil  # type: ignore[import-untyped]
from scipy.stats import pearsonr  # type: ignore[import-untyped]

from quant.common.reproducibility import canonical_json
from quant.research.global_ledger import GlobalResearchLedger
from quant.research.sequential import SequentialValidationGate

DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "fixtures"
    / "research_benchmark"
    / "core_manifest.json"
)

HISTORICAL_CANDIDATES = (
    "ts_returns(close, 5)",
    "ts_rank(close, 20)",
    "ts_zscore(volume, 20)",
    "ts_returns(vwap, 5)",
)


@contextmanager
def _writable_temp_directory(
    prefix: str, parent: str | Path | None,
) -> Iterator[Path]:
    base = Path(parent) if parent is not None else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{prefix}{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)


def load_benchmark_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load the versioned benchmark declaration without silently filling truth."""
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("research benchmark manifest must be an object")
    required = {
        "schema_version",
        "benchmark_id",
        "code_version",
        "seed",
        "alpha",
        "max_tests",
        "n_periods",
        "signal_scenarios",
        "deduplication",
        "pit_records",
        "pit_decision_times",
        "search_baseline",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError("benchmark manifest is missing: " + ", ".join(missing))
    if payload["schema_version"] != "research_benchmark_manifest_v1":
        raise ValueError("unsupported research benchmark manifest schema")
    if not 0.0 < float(payload["alpha"]) < 1.0:
        raise ValueError("benchmark alpha must be between zero and one")
    if int(payload["max_tests"]) < 1 or int(payload["n_periods"]) < 60:
        raise ValueError("benchmark budgets and period counts must be positive")
    return payload


def benchmark_data_fingerprint(manifest: dict[str, Any]) -> str:
    """Hash generated observations and their declared truth."""
    scenario_payloads = []
    for index, scenario in enumerate(manifest["signal_scenarios"]):
        data = _scenario_data(
            scenario,
            n_periods=int(manifest["n_periods"]),
            seed=_scenario_seed(int(manifest["seed"]), index, 0),
            candidate_count=int(manifest["max_tests"]),
        )
        scenario_payloads.append({
            "name": scenario["name"],
            "declaration": scenario,
            "truth_index": data["truth_index"],
            "redundant_indices": data["redundant_indices"],
            "target": np.round(data["target"], 12).tolist(),
            "candidates": np.round(data["candidates"], 12).tolist(),
        })
    payload = {
        "manifest": {
            key: value
            for key, value in manifest.items()
            if key != "dataset_fingerprint"
        },
        "generated_scenarios": scenario_payloads,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _scenario_seed(seed: int, scenario: int, replicate: int) -> int:
    sequence = np.random.SeedSequence([seed, scenario, replicate])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _normalise(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    scale = float(np.std(array))
    if not math.isfinite(scale) or scale <= 1e-12:
        raise ValueError("synthetic signal must have finite non-zero variance")
    normalised: np.ndarray = np.asarray(
        (array - float(np.mean(array))) / scale, dtype=float,
    )
    return normalised


def _scenario_data(
    scenario: dict[str, Any],
    *,
    n_periods: int,
    seed: int,
    candidate_count: int,
) -> dict[str, Any]:
    """Build one known-truth sample with independent null candidates."""
    if candidate_count < 2:
        raise ValueError("signal scenarios require a true and a null candidate")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n_periods)
    secondary = rng.normal(size=n_periods)
    noise = rng.normal(size=n_periods)
    redundant_indices: list[int] = []
    kind = str(scenario["kind"])
    strength = float(scenario["strength"])
    if not 0.0 < strength < 1.0:
        raise ValueError("signal strength must be between zero and one")
    if kind == "nonlinear":
        raw_signal = np.tanh(2.0 * x)
        signal = _normalise(raw_signal)
        target = 0.01 * (
            strength * signal + math.sqrt(1.0 - strength**2) * noise
        )
    elif kind == "interaction":
        signal = _normalise(x * secondary)
        target = 0.01 * (
            strength * signal + math.sqrt(1.0 - strength**2) * noise
        )
    elif kind == "regime":
        regime = (np.arange(n_periods) % 60 < 30).astype(float)
        signal = _normalise(x * regime)
        target = 0.01 * (
            strength * signal + math.sqrt(1.0 - strength**2) * noise
        )
    elif kind == "decay":
        signal = _normalise(x)
        time_weight = np.where(
            np.arange(n_periods) < int(n_periods * 0.65), strength, 0.0,
        )
        target = 0.01 * (time_weight * signal + 0.9 * noise)
    elif kind in {"linear", "redundant", "cost_sensitive"}:
        signal = _normalise(x)
        target = 0.01 * (
            strength * signal + math.sqrt(1.0 - strength**2) * noise
        )
        if kind == "redundant":
            if candidate_count < 3:
                raise ValueError(
                    "redundant scenarios require truth, redundancy and null"
                )
            redundant_indices = [1]
    else:
        raise ValueError(f"unsupported synthetic signal kind: {kind}")

    candidates: np.ndarray = np.empty((candidate_count, n_periods), dtype=float)
    candidates[0] = signal
    for index in redundant_indices:
        candidates[index] = _normalise(x + 0.85 * secondary)
    null_start = 1 + len(redundant_indices)
    candidates[null_start:] = rng.normal(
        size=(candidate_count - null_start, n_periods)
    )
    return {
        "target": target,
        "candidates": candidates,
        "truth_index": 0,
        "redundant_indices": redundant_indices,
        "expression": f"truth_{kind}",
    }


def wilson_interval(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("Wilson interval requires a non-empty sample")
    if not 0 <= successes <= total:
        raise ValueError("successes must be between zero and the sample size")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    proportion = successes / total
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    centre = (proportion + z_squared / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1.0 - proportion) / total
        + z_squared / (4 * total**2)
    ) / denominator
    lower = 0.0 if successes == 0 else max(0.0, centre - margin)
    upper = 1.0 if successes == total else min(1.0, centre + margin)
    return lower, upper


def evaluate_pit_records(
    records: list[dict[str, Any]],
    decision_times: list[str],
    *,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Exercise production PIT visibility with revisions and timestamp traps."""
    from quant.exceptions import PITViolation
    from quant.store.pit_store import PITStore

    def timestamp(value: Any) -> datetime | None:
        if value in (None, ""):
            return None
        parsed = datetime.fromisoformat(str(value))
        return parsed if parsed.tzinfo is not None else None

    with _writable_temp_directory("research-pit-", work_dir) as directory:
        store = PITStore(str(directory / "pit.db"))
        valid_records = []
        event_observations = {}
        missing_time_rejections = 0
        for record in records:
            published_at = timestamp(record.get("published_at"))
            available_at = timestamp(record.get("available_at"))
            if published_at is None or available_at is None:
                missing_time_rejections += 1
                continue
            visible_at = available_at + timedelta(
                seconds=float(record.get("processing_lag_seconds", 0))
            )
            event_id = str(record["event_id"])
            observation_time = str(
                record.get("observation_time")
                or published_at.date().isoformat()
            )
            event_observations[event_id] = observation_time
            valid_records.append({
                "record_id": str(
                    record.get("record_id")
                    or f"{event_id}-v{int(record['version'])}"
                ),
                "entity_id": event_id,
                "observation_time": observation_time,
                "announcement_time": published_at.isoformat(),
                "available_time": visible_at.isoformat(),
                "ingestion_time": visible_at.isoformat(),
                "value": record.get("value"),
                "version": int(record["version"]),
            })
        try:
            inserted = store.append_revisions(valid_records)
        except PITViolation as exc:
            raise ValueError("valid PIT fixture was rejected") from exc
        duplicate_eliminations = len(valid_records) - inserted

        correct_decisions = 0
        future_data_count = 0
        naive_future_data_count = 0
        selections = []
        for raw_decision_time in decision_times:
            decision_time = timestamp(raw_decision_time)
            if decision_time is None:
                raise ValueError("PIT decision times must be timezone-aware")
            selected_records = {}
            for event_id, observation_time in event_observations.items():
                selected = store.query(
                    event_id,
                    observation_time,
                    as_of=raw_decision_time,
                    simulation_time=raw_decision_time,
                )
                if selected is not None:
                    selected_records[event_id] = selected
            selected_versions = {
                event_id: int(record.version)
                for event_id, record in selected_records.items()
            }
            expected = {
                str(record["event_id"]): int(record["version"])
                for record in records
                if raw_decision_time in list(
                    record.get("expected_selected_at") or []
                )
            }
            correct_decisions += int(selected_versions == expected)
            for record in selected_records.values():
                available_at = timestamp(record.available_time)
                published_at = timestamp(record.announcement_time)
                future_data_count += int(
                    available_at is None
                    or available_at > decision_time
                    or published_at is not None
                    and published_at > decision_time
                )

            naive_by_event: dict[str, dict[str, Any]] = {}
            for record in records:
                published_at = timestamp(record.get("published_at"))
                if published_at is None or published_at > decision_time:
                    continue
                event_id = str(record["event_id"])
                previous_naive = naive_by_event.get(event_id)
                if previous_naive is None or int(record["version"]) > int(
                    previous_naive["version"]
                ):
                    naive_by_event[event_id] = record
            for record in naive_by_event.values():
                available_at = timestamp(record.get("available_at"))
                naive_future_data_count += int(
                    available_at is None
                    or available_at + timedelta(
                        seconds=float(record.get("processing_lag_seconds", 0))
                    ) > decision_time
                )
            selections.append({
                "decision_time": raw_decision_time,
                "selected": selected_versions,
                "expected": expected,
            })

        return {
            "decision_count": len(decision_times),
            "future_data_count": future_data_count,
            "naive_future_data_count": naive_future_data_count,
            "event_version_accuracy": (
                correct_decisions / max(1, len(decision_times))
            ),
            "missing_time_rejections": missing_time_rejections,
            "duplicate_version_eliminations": duplicate_eliminations,
            "selections": selections,
            "availability_rule": (
                "PITStore.query: available_time <= as_of and "
                "announcement_time <= as_of"
            ),
            "implementation": "production_pit_store",
        }


class ResearchBenchmark:
    """Execute deterministic scenarios against the production research gates."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        *,
        work_dir: str | Path | None = None,
    ) -> None:
        self.manifest = load_benchmark_manifest(manifest_path)
        self.work_dir = Path(work_dir) if work_dir is not None else None
        self._owned_work_paths: set[Path] = set()

    def _work_path(self, prefix: str) -> Path:
        base = (self.work_dir or Path(tempfile.gettempdir())).resolve()
        base.mkdir(parents=True, exist_ok=True)
        # Windows sandbox ACLs on mkdtemp directories can block SQLite.
        path = base / f"{prefix}-{uuid.uuid4().hex}"
        path.mkdir()
        if self.work_dir is None:
            self._owned_work_paths.add(path)
        return path

    def _release_work_path(self, path: Path) -> None:
        if path not in self._owned_work_paths:
            return
        resolved = path.resolve()
        if resolved.parent != Path(tempfile.gettempdir()).resolve():
            raise RuntimeError("refusing to clean an unowned benchmark path")
        self._owned_work_paths.remove(path)
        shutil.rmtree(resolved)

    def _declaration(self, sequence: int) -> dict[str, Any]:
        return {
            "research_program": f"benchmark-null-{sequence}",
            "economic_hypothesis_group": "pure-noise",
            "universe": "synthetic-null-v1",
            "target": "forward_returns",
            "horizon": 1,
            "declared_family_version": self.manifest["code_version"],
        }

    def run_null(
        self,
        *,
        null_repeats: int = 1000,
        max_tests: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run independent all-null repeated-look sequences through SQLite."""
        if null_repeats < 1:
            raise ValueError("null_repeats must be positive")
        looks = int(
            self.manifest["max_tests"] if max_tests is None else max_tests
        )
        if looks < 1:
            raise ValueError("max_tests must be positive")
        alpha = float(self.manifest["alpha"])
        actual_seed = int(self.manifest["seed"] if seed is None else seed)
        n_periods = int(self.manifest["n_periods"])
        null_scenario = len(self.manifest["signal_scenarios"]) + 1
        work_path = self._work_path("null")
        store = GlobalResearchLedger(work_path / "ledger.db")
        gate = SequentialValidationGate(store)
        false_sequences = 0
        false_discoveries = 0
        decisions_count = 0
        metric_computations = 0
        alpha_spent = 0.0
        statuses: Counter[str] = Counter()
        try:
            for sequence in range(null_repeats):
                rng = np.random.default_rng(
                    _scenario_seed(actual_seed, null_scenario, sequence)
                )
                target = rng.normal(size=n_periods)
                declaration = self._declaration(sequence)
                gate.declare_family(
                    "pure-noise",
                    declaration,
                    alpha=alpha,
                    max_tests=looks,
                )
                sequence_discoveries = 0
                for look in range(looks):
                    values = rng.normal(size=n_periods)
                    test = pearsonr(values, target)
                    p_value = float(test.pvalue)
                    metric_computations += 1
                    run_id = f"null-{sequence}-look-{look}"
                    data_fingerprint = hashlib.sha256(
                        values.tobytes() + target.tobytes()
                    ).hexdigest()
                    evaluation = store.record_evaluation(
                        expression=f"null_candidate_{look}",
                        parameters={},
                        trial_family="pure-noise",
                        family_declaration=declaration,
                        run_id=run_id,
                        source="synthetic_null",
                        source_trial_id=f"look-{look}",
                        data_fingerprint=data_fingerprint,
                        code_version=self.manifest["code_version"],
                        metrics={
                            "p_value": p_value,
                            "oos_ic": float(test.statistic),
                        },
                        validation_protocol={
                            "suite": "pure_noise",
                            "look_index": look + 1,
                            "evaluation": "independent_normal_pearson",
                        },
                    )
                    decision = gate.evaluate(
                        evaluation_id=evaluation["evaluation_id"],
                        run_id=run_id,
                        p_value=p_value,
                    )
                    decisions_count += 1
                    alpha_spent += float(decision["alpha_allocation"])
                    statuses[str(decision["status"])] += 1
                    sequence_discoveries += int(bool(decision["passed"]))
                false_sequences += int(sequence_discoveries > 0)
                false_discoveries += sequence_discoveries
        finally:
            try:
                store.close()
            finally:
                self._release_work_path(work_path)

        fwer_interval = wilson_interval(false_sequences, null_repeats)
        unexpected = {
            status: count
            for status, count in sorted(statuses.items())
            if status not in {"accepted", "rejected"}
        }
        return {
            "n_sequences": null_repeats,
            "looks_per_sequence": looks,
            "n_evaluations": null_repeats * looks,
            "n_decisions": decisions_count,
            "metric_computations": metric_computations,
            "seed": actual_seed,
            "alpha": alpha,
            "alpha_spent_total": alpha_spent,
            "false_discoveries": false_discoveries,
            "sequences_with_false_discovery": false_sequences,
            "fwer": false_sequences / null_repeats,
            "fwer_ci_95": list(fwer_interval),
            "fdr": false_sequences / null_repeats,
            "fdr_ci_95": list(fwer_interval),
            "fwer_upper_bound": fwer_interval[1],
            "fwer_limit": alpha + 0.02,
            "fwer_upper_within_limit": fwer_interval[1] <= alpha + 0.02,
            "minimum_null_repeats_met": null_repeats >= 1000,
            "unexpected_statuses": unexpected,
            "promotion_definition": "sequential_gate_accepted_before_final_holdout",
            "fdr_definition": "mean_false_discovery_proportion_all_null_sequences",
            "null_data_model": "independent_standard_normal_pearson",
        }

    def run_signal_recovery(self, *, repeats: int = 24) -> list[dict[str, Any]]:
        """Measure known-truth recovery using only OOS p-values for promotion."""
        if repeats < 1:
            raise ValueError("signal repeats must be positive")
        alpha = float(self.manifest["alpha"])
        looks = int(self.manifest["max_tests"])
        n_periods = int(self.manifest["n_periods"])
        split = n_periods // 2
        work_path = self._work_path("signals")
        store = GlobalResearchLedger(work_path / "ledger.db")
        gate = SequentialValidationGate(store)
        results = []
        try:
            for scenario_index, scenario in enumerate(
                self.manifest["signal_scenarios"]
            ):
                true_detections = 0
                direction_correct = 0
                sign_consistent_oos = 0
                false_discoveries = 0
                redundant_detections = 0
                redundant_opportunities = 0
                redundant_candidate_count = 0
                total_discoveries = 0
                fdp_sum = 0.0
                decisions_count = 0
                alpha_spent = 0.0
                net_utilities = []
                oos_correlations = []
                statuses: Counter[str] = Counter()
                for replicate in range(repeats):
                    data = _scenario_data(
                        scenario,
                        n_periods=n_periods,
                        seed=_scenario_seed(
                            int(self.manifest["seed"]), scenario_index, replicate,
                        ),
                        candidate_count=looks,
                    )
                    declaration = {
                        "research_program": (
                            f"benchmark-signal-{scenario['name']}-{replicate}"
                        ),
                        "economic_hypothesis_group": scenario["kind"],
                        "universe": "synthetic-signal-v1",
                        "target": "forward_returns",
                        "horizon": 1,
                        "declared_family_version": self.manifest["code_version"],
                    }
                    gate.declare_family(
                        str(scenario["name"]),
                        declaration,
                        alpha=alpha,
                        max_tests=looks,
                    )
                    target = np.asarray(data["target"], dtype=float)
                    candidates = np.asarray(data["candidates"], dtype=float)
                    redundant_indices = {
                        int(index) for index in data["redundant_indices"]
                    }
                    redundant_candidate_count = len(redundant_indices)
                    redundant_opportunities += redundant_candidate_count
                    true_values = candidates[0]
                    development_correlation = float(pearsonr(
                        true_values[:split], target[:split],
                    ).statistic)
                    expected_sign = int(scenario["expected_sign"])
                    direction_correct += int(
                        math.copysign(1.0, development_correlation)
                        == expected_sign
                    )
                    middle = split + (n_periods - split) // 2
                    early_ic = float(pearsonr(
                        true_values[split:middle], target[split:middle],
                    ).statistic)
                    late_ic = float(pearsonr(
                        true_values[middle:], target[middle:],
                    ).statistic)
                    sign_consistent_oos += int(
                        math.copysign(1.0, early_ic) == expected_sign
                        and math.copysign(1.0, late_ic) == expected_sign
                    )
                    oos_correlations.append(float(pearsonr(
                        true_values[split:], target[split:],
                    ).statistic))
                    positions = np.sign(true_values[split:])
                    turnover = np.abs(np.diff(positions, prepend=0.0)) / 2.0
                    gross_utility = float(np.mean(positions * target[split:]))
                    net_utilities.append(
                        gross_utility
                        - float(scenario["cost_rate"]) * float(np.mean(turnover))
                    )

                    replicate_false = 0
                    replicate_total = 0
                    for candidate_index in range(looks):
                        values = candidates[candidate_index]
                        test = pearsonr(values[split:], target[split:])
                        p_value = float(test.pvalue)
                        run_id = (
                            f"signal-{scenario_index}-{replicate}-{candidate_index}"
                        )
                        evaluation = store.record_evaluation(
                            expression=(
                                str(data["expression"])
                                if candidate_index == 0
                                else f"redundant_candidate_{candidate_index}"
                                if candidate_index in redundant_indices
                                else f"null_candidate_{candidate_index}"
                            ),
                            parameters={},
                            trial_family=str(scenario["name"]),
                            family_declaration=declaration,
                            run_id=run_id,
                            source="synthetic_signal",
                            source_trial_id=f"candidate-{candidate_index}",
                            data_fingerprint=(
                                f"signal-{scenario_index}-{replicate}"
                            ),
                            code_version=self.manifest["code_version"],
                            metrics={
                                "p_value": p_value,
                                "oos_ic": float(test.statistic),
                            },
                            validation_protocol={
                                "suite": "signal_recovery",
                                "split": "second_half_oos",
                            },
                        )
                        decision = gate.evaluate(
                            evaluation_id=evaluation["evaluation_id"],
                            run_id=run_id,
                            p_value=p_value,
                        )
                        decisions_count += 1
                        alpha_spent += float(decision["alpha_allocation"])
                        statuses[str(decision["status"])] += 1
                        if not decision["passed"]:
                            continue
                        replicate_total += 1
                        if candidate_index == int(data["truth_index"]):
                            true_detections += 1
                        elif candidate_index in redundant_indices:
                            redundant_detections += 1
                        else:
                            replicate_false += 1
                    false_discoveries += replicate_false
                    total_discoveries += replicate_total
                    fdp_sum += replicate_false / max(1, replicate_total)

                power_interval = wilson_interval(true_detections, repeats)
                results.append({
                    "name": scenario["name"],
                    "kind": scenario["kind"],
                    "strength": float(scenario["strength"]),
                    "repeats": repeats,
                    "n_decisions": decisions_count,
                    "alpha_spent_total": alpha_spent,
                    "true_detections": true_detections,
                    "power": true_detections / repeats,
                    "power_ci_95": list(power_interval),
                    "direction_accuracy": direction_correct / repeats,
                    "oos_sign_consistency": sign_consistent_oos / repeats,
                    "mean_true_oos_ic": float(np.mean(oos_correlations)),
                    "false_discoveries": false_discoveries,
                    "redundant_detections": redundant_detections,
                    "redundant_detection_opportunities": redundant_opportunities,
                    "redundant_detection_rate": (
                        redundant_detections / redundant_opportunities
                        if redundant_opportunities
                        else 0.0
                    ),
                    "null_candidates_per_replicate": (
                        looks - 1 - redundant_candidate_count
                    ),
                    "total_discoveries": total_discoveries,
                    "fdr": fdp_sum / repeats,
                    "true_signal_net_utility_mean": float(np.mean(net_utilities)),
                    "true_signal_net_positive_rate": float(
                        np.mean(np.asarray(net_utilities) > 0.0)
                    ),
                    "unexpected_statuses": {
                        status: count
                        for status, count in sorted(statuses.items())
                        if status not in {"accepted", "rejected"}
                    },
                    "evaluation_protocol": "second_half_oos_pearson",
                })
        finally:
            try:
                store.close()
            finally:
                self._release_work_path(work_path)
        return results

    def run_deduplication(self) -> dict[str, Any]:
        """Measure avoided metric computations across equivalent cross-run ASTs."""
        config = self.manifest["deduplication"]
        unique_count = int(config["unique_expressions"])
        variants = int(config["spellings_per_expression"])
        work_path = self._work_path("dedup")
        store = GlobalResearchLedger(work_path / "ledger.db")
        metric_computations = 0
        lookup_count = 0
        reused_requests = 0
        negative_requests = 0
        reused_negative = 0
        validation_protocol = {"suite": "ast_deduplication"}
        family_declaration = {
            "research_program": "benchmark-deduplication",
            "economic_hypothesis_group": "ast-equivalence",
            "universe": "synthetic-dedup-v1",
            "target": "forward_returns",
            "horizon": 1,
            "declared_family_version": self.manifest["code_version"],
        }
        try:
            for variant in range(variants):
                run_id = f"dedup-run-{variant}"
                for index in range(unique_count):
                    ast_hash = hashlib.sha256(
                        f"benchmark-ast-{index}".encode()
                    ).hexdigest()
                    status = "failed_fdr" if index % 2 == 0 else "ok"
                    negative_requests += int(status != "ok")
                    lookup_count += 1
                    cached = next((
                        evaluation
                        for evaluation in store.replay(ast_hash=ast_hash)
                        if evaluation["data_fingerprint"] == "dedup-panel-v1"
                        and evaluation["validation_protocol"] == (
                            validation_protocol
                        )
                        and evaluation["code_version"] == (
                            self.manifest["code_version"]
                        )
                    ), None)
                    if cached is None:
                        metric_computations += 1
                        metrics = {
                            "p_value": 0.9 if status != "ok" else 0.001,
                        }
                    else:
                        reused_requests += 1
                        reused_negative += int(status != "ok")
                        metrics = dict(cached["metrics"])
                        status = str(cached["status"])
                    store.record_evaluation(
                        expression=f"spelling_{variant}_candidate_{index}",
                        canonical=f"canonical_candidate_{index}",
                        ast_hash=ast_hash,
                        parameters={},
                        trial_family="dedup-benchmark",
                        family_declaration=family_declaration,
                        run_id=run_id,
                        source="dedup_benchmark",
                        source_trial_id=f"request-{variant}-{index}",
                        data_fingerprint="dedup-panel-v1",
                        code_version=self.manifest["code_version"],
                        metrics=metrics,
                        status=status,
                        validation_protocol=validation_protocol,
                    )
            evaluations = store.list_evaluations()
            observations = sum(
                len(evaluation["observations"]) for evaluation in evaluations
            )
        finally:
            try:
                store.close()
            finally:
                self._release_work_path(work_path)
        requests = unique_count * variants
        return {
            "requests": requests,
            "metric_computations": metric_computations,
            "lookup_count": lookup_count,
            "reused_requests": reused_requests,
            "duplicate_evaluation_elimination_rate": reused_requests / requests,
            "negative_result_requests": negative_requests,
            "reused_negative_results": reused_negative,
            "negative_result_reuse_rate": reused_negative / negative_requests,
            "persisted_evaluations": len(evaluations),
            "persisted_observations": observations,
            "identity": "ast_hash + data + validation_protocol + code_version",
            "reuse_source": "global_ledger_replay",
        }

    def run_search_baselines(self) -> dict[str, Any]:
        """Run GP and independent random search with equal actual evaluations."""
        from quant.factors.mining.gp_v2.initialization.heuristic_seeding import (
            SeedingConfig,
        )
        from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Config
        from quant.factors.mining.gp_v2.unified_search import GPv2UnifiedSearch

        config = self.manifest["search_baseline"]
        rng = np.random.default_rng(int(self.manifest["seed"]))
        n_dates = int(config["n_dates"])
        n_assets = int(config["n_assets"])
        dates = pd.bdate_range("2024-01-02", periods=n_dates)
        assets = [f"BENCH-{index:02d}" for index in range(n_assets)]
        returns = rng.normal(0.0002, 0.012, (n_dates, n_assets))
        close = pd.DataFrame(
            20.0 * np.exp(np.cumsum(returns, axis=0)),
            index=dates,
            columns=assets,
        )
        volume = pd.DataFrame(
            rng.lognormal(15.0, 0.3, (n_dates, n_assets)),
            index=dates,
            columns=assets,
        )
        panel = {
            "open": close * 0.999,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": volume,
            "vwap": close * 1.0001,
            "turnover": volume / 1_000_000.0,
        }
        forward_returns = close.pct_change().shift(-1)
        population = int(config["population_size"])
        generations = int(config["gp_generations"])
        evaluation_budget = population * generations
        results: dict[str, dict[str, Any]] = {}
        for name, configured_generations, configured_population in (
            ("gp_v2", generations, population),
            ("random_initial_population", 1, 0),
        ):
            seeding_config = None
            selection = "heuristic_seeded_genetic_programming"
            if name == "random_initial_population":
                configured_population = int(results["gp_v2"]["n_evaluations"])
                seeding_config = SeedingConfig(
                    template_ratio=0.0,
                    alpha_ratio=0.0,
                    technical_ratio=0.0,
                    random_ratio=1.0,
                    max_depth=int(config["max_depth"]),
                    min_depth=2,
                )
                selection = "independent_random_expression_population"
            tracemalloc.start()
            process = psutil.Process()
            rss_before = process.memory_info().rss / 1024**2
            started = time.perf_counter()
            try:
                search = GPv2UnifiedSearch(
                    panel=panel,
                    forward_returns=forward_returns,
                    gp_config=GPv2Config(
                        population_size=configured_population,
                        max_generations=configured_generations,
                        max_depth=int(config["max_depth"]),
                        seeding_config=seeding_config,
                        n_jobs=1,
                        resume_from_checkpoint=False,
                        use_environmental_selection=False,
                        use_panel_ic=True,
                    ),
                    random_state=int(self.manifest["seed"]),
                    max_factors=5,
                )
                history = search.search()
                best_factors = history.get_top_k(1)
                if not best_factors:
                    raise RuntimeError(f"{name} produced no evaluated candidate")
                best = best_factors[0]
                trial_ledger = search.get_trial_ledger()
                runtime_seconds = time.perf_counter() - started
                _current, peak = tracemalloc.get_traced_memory()
                numeric = (
                    float(best.icir),
                    float(best.stability),
                    float(best.decay),
                    float(best.turnover),
                )
                if not all(math.isfinite(value) for value in numeric):
                    raise RuntimeError(f"{name} produced non-finite search metrics")
                n_evaluations = int(trial_ledger["n_evaluations"])
                if n_evaluations < 1:
                    raise RuntimeError(f"{name} recorded no actual evaluations")
                results[name] = {
                    "configured_generations": configured_generations,
                    "configured_population": configured_population,
                    "configured_evaluation_budget": evaluation_budget,
                    "evaluation_budget_semantics": (
                        "configured cap is a maximum; random search is sized "
                        "to the GP actual metric-evaluation count"
                    ),
                    "matched_evaluation_budget": n_evaluations,
                    "selection": selection,
                    "seed": int(self.manifest["seed"]),
                    "n_trials": int(trial_ledger["n_trials"]),
                    "n_evaluations": n_evaluations,
                    "best_expression": str(best.expression),
                    "best_icir": float(best.icir),
                    "stability": float(best.stability),
                    "decay": float(best.decay),
                    "turnover": float(best.turnover),
                    "net_utility": (
                        float(best.icir)
                        - float(config["turnover_penalty"]) * float(best.turnover)
                    ),
                    "net_utility_definition": "best_icir - turnover_penalty * turnover",
                    "runtime_seconds": runtime_seconds,
                    "peak_traced_mb": peak / 1024**2,
                    "rss_before_mb": rss_before,
                    "rss_after_mb": process.memory_info().rss / 1024**2,
                }
            finally:
                tracemalloc.stop()
        if (
            results["gp_v2"]["n_evaluations"]
            != results["random_initial_population"]["n_evaluations"]
        ):
            raise RuntimeError(
                "random baseline did not match the GP actual evaluation budget"
            )
        return results

    def run_historical_snapshot(
        self, snapshot_path: str | Path,
    ) -> dict[str, Any]:
        """Evaluate fixed candidates on one verified, immutable real-data panel."""
        import csv

        from quant.data.snapshot import SnapshotLoader, SnapshotManager
        from quant.services.advanced_mining.unified_evaluator import (
            UnifiedEvaluator,
            evaluate_final_panel_metrics,
        )

        path = Path(snapshot_path)
        manager = SnapshotManager(root=path.parent)
        snapshot = manager.load(path.name)
        if snapshot.granularity != "1d" or not snapshot.checksum:
            raise ValueError(
                "historical benchmark requires a checksummed daily snapshot"
            )
        SnapshotLoader(root=path.parent).load_market_data(path.name)
        with (path / "market" / "daily.csv").open(
            encoding="utf-8", newline="",
        ) as handle:
            records = list(csv.DictReader(handle))
        raw = pd.DataFrame(records)
        required = {"date", "code", "open", "high", "low", "close", "volume", "vwap"}
        if not required.issubset(raw.columns):
            raise ValueError("historical snapshot is missing multi-asset raw fields")
        if raw.duplicated(["date", "code"]).any():
            raise ValueError("historical snapshot contains duplicate date/asset rows")
        for field in ("open", "high", "low", "close", "volume", "vwap"):
            raw[field] = pd.to_numeric(raw[field], errors="raise")
        panel = {
            field: raw.pivot(index="date", columns="code", values=field).sort_index()
            for field in ("open", "high", "low", "close", "volume", "vwap")
        }
        for values in panel.values():
            values.index = pd.DatetimeIndex(pd.to_datetime(values.index))
        close = panel["close"]
        if len(close) < 60 or len(close.columns) < 3:
            raise ValueError("historical benchmark requires 60 dates and 3 assets")
        for field, values in panel.items():
            if not values.index.equals(close.index) or not values.columns.equals(
                close.columns
            ):
                raise ValueError(f"historical field {field} is not aligned")
            numeric = values.to_numpy(dtype=float)
            if not np.isfinite(numeric).all():
                raise ValueError(
                    f"historical field {field} is incomplete or non-finite"
                )
        forward_returns = close.pct_change().shift(-1)
        declaration = {
            "research_program": "benchmark-historical-fixed-candidates-v1",
            "economic_hypothesis_group": "historical-fixed-candidates",
            "universe": snapshot.snapshot_id,
            "target": "next_day_close_return",
            "horizon": 1,
            "declared_family_version": (
                f"{self.manifest['code_version']}:{snapshot.checksum}"
            ),
        }
        work_path = self._work_path("historical")
        store = GlobalResearchLedger(work_path / "ledger.db")
        gate = SequentialValidationGate(store)
        results = []
        statuses: Counter[str] = Counter()
        try:
            gate.declare_family(
                "historical-fixed-candidates",
                declaration,
                alpha=float(self.manifest["alpha"]),
                max_tests=len(HISTORICAL_CANDIDATES),
            )
            evaluator = UnifiedEvaluator(panel, forward_returns)
            for index, expression in enumerate(HISTORICAL_CANDIDATES):
                factor = evaluator.evaluate_expression(expression)
                split = len(close) // 2
                metrics = evaluate_final_panel_metrics(
                    factor.iloc[split:], forward_returns.iloc[split:],
                )
                if int(metrics["n_periods"]) < 2 or not all(
                    math.isfinite(float(value))
                    for key, value in metrics.items()
                    if key != "n_periods"
                ):
                    raise RuntimeError(
                        "historical metrics are insufficient or non-finite"
                    )
                run_id = f"historical-{snapshot.checksum[:12]}-{index}"
                evaluation = store.record_evaluation(
                    expression=expression,
                    parameters={},
                    trial_family="historical-fixed-candidates",
                    family_declaration=declaration,
                    run_id=run_id,
                    source="immutable_historical_snapshot",
                    source_trial_id=f"candidate-{index}",
                    data_fingerprint=snapshot.checksum,
                    evidence_snapshot_id=snapshot.snapshot_id,
                    code_version=self.manifest["code_version"],
                    metrics=metrics,
                    validation_protocol={
                        "suite": "historical_snapshot",
                        "metric": "second_half_oos_production_panel_rank_ic",
                        "price_adjustment": "source_declared",
                    },
                )
                decision = gate.evaluate(
                    evaluation_id=evaluation["evaluation_id"],
                    run_id=run_id,
                    p_value=metrics["p_value"],
                )
                statuses[str(decision["status"])] += 1
                results.append({
                    "expression": expression,
                    **metrics,
                    "decision": decision,
                })
        finally:
            try:
                store.close()
            finally:
                self._release_work_path(work_path)
        return {
            "status": "evaluated",
            "snapshot_id": snapshot.snapshot_id,
            "dataset_name": snapshot.dataset_name,
            "dataset_version": snapshot.dataset_version,
            "source": snapshot.source,
            "checksum": snapshot.checksum,
            "effective_start": snapshot.effective_start,
            "effective_end": snapshot.effective_end,
            "n_assets": len(close.columns),
            "n_dates": len(close),
            "candidate_expressions": list(HISTORICAL_CANDIDATES),
            "evaluation_protocol": "second_half_oos_production_panel_rank_ic",
            "unexpected_statuses": {
                status: count
                for status, count in sorted(statuses.items())
                if status not in {"accepted", "rejected"}
            },
            "results": results,
        }

    def run(
        self,
        *,
        suite: str = "core",
        null_repeats: int = 1000,
        signal_repeats: int = 24,
        historical_snapshot: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run a declared suite and hash only its deterministic summary."""
        if suite not in {"core", "statistical"}:
            raise ValueError("suite must be core or statistical")
        expected_fingerprint = str(self.manifest["dataset_fingerprint"])
        if benchmark_data_fingerprint(self.manifest) != expected_fingerprint:
            raise ValueError("benchmark data no longer matches its manifest")
        started = time.perf_counter()
        null = self.run_null(null_repeats=null_repeats)
        signals = self.run_signal_recovery(repeats=signal_repeats)
        deduplication = self.run_deduplication()
        pit = evaluate_pit_records(
            self.manifest["pit_records"], self.manifest["pit_decision_times"],
        )
        search = self.run_search_baselines() if suite == "core" else {}
        historical = (
            self.run_historical_snapshot(historical_snapshot)
            if historical_snapshot is not None
            else {"status": "not_provided", "results": []}
        )
        unexpected_statuses = {
            "null": null["unexpected_statuses"],
            "signals": {
                result["name"]: result["unexpected_statuses"]
                for result in signals
                if result["unexpected_statuses"]
            },
            "historical": historical.get("unexpected_statuses", {}),
        }
        no_unexpected_statuses = not unexpected_statuses["null"] and not (
            unexpected_statuses["signals"]
        ) and not unexpected_statuses["historical"]
        statistical_gate_passed = (
            null["minimum_null_repeats_met"]
            and null["fwer_upper_within_limit"]
            and no_unexpected_statuses
            and pit["future_data_count"] == 0
        )
        acceptance = {
            "minimum_null_repeats_met": null["minimum_null_repeats_met"],
            "fwer_upper_within_limit": null["fwer_upper_within_limit"],
            "no_unexpected_statuses": no_unexpected_statuses,
            "pit_future_data_free": pit["future_data_count"] == 0,
            "search_baselines_executed": suite == "core" and bool(search),
            "historical_snapshot_evaluated": historical["status"] == "evaluated",
            "statistical_gate_passed": statistical_gate_passed,
            "core_suite_complete": statistical_gate_passed and bool(search),
            "production_active_approved": False,
        }
        deterministic_search = {
            name: {
                key: value
                for key, value in result.items()
                if key not in {
                    "runtime_seconds",
                    "peak_traced_mb",
                    "rss_before_mb",
                    "rss_after_mb",
                }
            }
            for name, result in search.items()
        }
        summary = {
            "schema_version": "research_benchmark_summary_v1",
            "suite": suite,
            "manifest": self.manifest,
            "synthetic": {
                "null": null,
                "signal_recovery": signals,
                "deduplication": deduplication,
                "pit": pit,
            },
            "search_baselines": deterministic_search,
            "historical_snapshot": historical,
            "acceptance": acceptance,
        }
        return {
            "schema_version": "research_benchmark_report_v1",
            "suite": suite,
            "manifest": self.manifest,
            "synthetic": summary["synthetic"],
            "search_baselines": search,
            "historical_snapshot": historical,
            "acceptance": acceptance,
            "performance": {"runtime_seconds": time.perf_counter() - started},
            "summary": summary,
            "summary_sha256": hashlib.sha256(
                canonical_json(summary).encode()
            ).hexdigest(),
            "interpretation": (
                "Research-gate evidence only; synthetic and historical snapshot "
                "results are separate and do not approve real alpha, production "
                "active status, portfolio increment, or a 20-day grey release."
            ),
        }


__all__ = [
    "DEFAULT_MANIFEST",
    "ResearchBenchmark",
    "benchmark_data_fingerprint",
    "evaluate_pit_records",
    "load_benchmark_manifest",
    "wilson_interval",
]
