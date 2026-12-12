"""Research-system benchmark contracts, separate from production alpha claims."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.common.errors import SnapshotIntegrityError
from quant.data.snapshot import SnapshotManager
from quant.research.benchmark import (
    ResearchBenchmark,
    benchmark_data_fingerprint,
    evaluate_pit_records,
    load_benchmark_manifest,
    wilson_interval,
)

MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "research_benchmark"
    / "core_manifest.json"
)


def _make_immutable_snapshot(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "market").mkdir(parents=True)
    (source / "meta").mkdir()
    rng = np.random.default_rng(731)
    dates = pd.bdate_range("2024-01-02", periods=80)
    assets = [f"TEST-{index:02d}" for index in range(12)]
    close = pd.DataFrame(
        20.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (80, 12)), axis=0)),
        index=dates,
        columns=assets,
    )
    volume = pd.DataFrame(
        rng.integers(100_000, 500_000, (80, 12)),
        index=dates,
        columns=assets,
    )
    rows = []
    for date in dates:
        for asset in assets:
            price = float(close.loc[date, asset])
            rows.append({
                "date": date.date().isoformat(),
                "code": asset,
                "open": price * 0.999,
                "high": price * 1.002,
                "low": price * 0.998,
                "close": price,
                "volume": float(volume.loc[date, asset]),
                "vwap": price * 1.0001,
            })
    pd.DataFrame(rows).to_csv(source / "market" / "daily.csv", index=False)
    pd.DataFrame({
        "code": assets,
        "name": assets,
        "listing_date": "2000-01-01",
        "delisting_date": "",
        "exchange": "TEST",
    }).to_csv(source / "meta" / "security.csv", index=False)
    manager = SnapshotManager(root=tmp_path / "snapshots")
    manager.create(
        snapshot_id="HISTORICAL-CONTRACT-V1",
        source_dir=source,
        dataset_name="historical-contract",
        dataset_version="v1",
        source="test",
        effective_start="2024-01-02",
        effective_end=dates[-1].date().isoformat(),
        record_count=len(rows),
    )
    return manager.path("HISTORICAL-CONTRACT-V1")


def test_manifest_fixes_truth_scenarios_seed_and_data_fingerprint():
    manifest = load_benchmark_manifest(MANIFEST)

    assert manifest["schema_version"] == "research_benchmark_manifest_v1"
    assert manifest["seed"] == 20261125
    assert manifest["alpha"] == pytest.approx(0.05)
    assert manifest["max_tests"] == 20
    assert {
        scenario["kind"] for scenario in manifest["signal_scenarios"]
    } == {
        "linear",
        "nonlinear",
        "interaction",
        "redundant",
        "regime",
        "decay",
        "cost_sensitive",
    }
    assert manifest["dataset_fingerprint"] == benchmark_data_fingerprint(manifest)

    changed_cost = deepcopy(manifest)
    changed_cost["signal_scenarios"][0]["cost_rate"] += 0.001
    assert benchmark_data_fingerprint(changed_cost) != (
        manifest["dataset_fingerprint"]
    )
    changed_alpha = deepcopy(manifest)
    changed_alpha["alpha"] = 0.01
    assert benchmark_data_fingerprint(changed_alpha) != (
        manifest["dataset_fingerprint"]
    )
    changed_deduplication = deepcopy(manifest)
    changed_deduplication["deduplication"]["unique_expressions"] += 1
    assert benchmark_data_fingerprint(changed_deduplication) != (
        manifest["dataset_fingerprint"]
    )
    changed_search = deepcopy(manifest)
    changed_search["search_baseline"]["n_assets"] += 1
    assert benchmark_data_fingerprint(changed_search) != (
        manifest["dataset_fingerprint"]
    )


def test_wilson_interval_matches_closed_form_reference(tmp_path):
    lower, upper = wilson_interval(50, 1000)

    z = 1.959963984540054
    p = 0.05
    denominator = 1.0 + z * z / 1000
    centre = (p + z * z / 2000) / denominator
    margin = z * math.sqrt(
        p * (1 - p) / 1000 + z * z / (4 * 1000**2)
    ) / denominator
    assert lower == pytest.approx(centre - margin)
    assert upper == pytest.approx(centre + margin)
    assert wilson_interval(0, 1000)[0] == 0.0
    assert wilson_interval(1000, 1000)[1] == 1.0
    with pytest.raises(ValueError, match="non-empty"):
        wilson_interval(0, 0)

    with pytest.raises(ValueError, match="max_tests"):
        ResearchBenchmark(MANIFEST, work_dir=tmp_path).run_null(
            null_repeats=1, max_tests=0,
        )


def test_null_sequences_spend_real_sequential_budget(tmp_path):
    benchmark = ResearchBenchmark(MANIFEST, work_dir=tmp_path)

    result = benchmark.run_null(null_repeats=30, max_tests=5)

    assert result["n_sequences"] == 30
    assert result["n_evaluations"] == 150
    assert result["n_decisions"] == 150
    assert result["metric_computations"] == 150
    assert result["alpha"] == pytest.approx(0.05)
    assert result["alpha_spent_total"] == pytest.approx(1.5)
    assert result["fwer"] == pytest.approx(
        result["sequences_with_false_discovery"] / 30
    )
    assert result["fdr"] == pytest.approx(result["fwer"])
    assert result["fwer_ci_95"][0] <= result["fwer"] <= (
        result["fwer_ci_95"][1]
    )
    assert result["unexpected_statuses"] == {}
    assert result["promotion_definition"] == (
        "sequential_gate_accepted_before_final_holdout"
    )


def test_null_p_values_are_computed_from_independent_noise(
    tmp_path, monkeypatch,
):
    benchmark = ResearchBenchmark(MANIFEST, work_dir=tmp_path)
    from quant.research import benchmark as benchmark_module

    real_pearsonr = benchmark_module.pearsonr
    calls = 0
    targets = []

    def observed_pearsonr(x, y):
        nonlocal calls
        calls += 1
        targets.append(y.copy())
        return real_pearsonr(x, y)

    monkeypatch.setattr(
        benchmark_module, "pearsonr", observed_pearsonr,
    )
    result = benchmark.run_null(null_repeats=2, max_tests=3)

    assert calls == 6
    assert result["metric_computations"] == 6
    assert result["null_data_model"] == "independent_standard_normal_pearson"
    for sequence in range(2):
        for look in range(1, 3):
            np.testing.assert_array_equal(
                targets[sequence * 3], targets[sequence * 3 + look],
            )


def test_statistical_failures_are_not_converted_to_skips(
    tmp_path, monkeypatch,
):
    benchmark = ResearchBenchmark(MANIFEST, work_dir=tmp_path)

    def fail(*_args, **_kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        "quant.research.benchmark.SequentialValidationGate.evaluate", fail,
    )
    with pytest.raises(RuntimeError, match="database unavailable"):
        benchmark.run_null(null_repeats=2, max_tests=2)


def test_default_null_run_releases_owned_temporary_ledger(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(
        "quant.research.benchmark.tempfile.gettempdir", lambda: str(tmp_path),
    )
    benchmark = ResearchBenchmark(MANIFEST)

    result = benchmark.run_null(null_repeats=1, max_tests=2)

    assert result["n_decisions"] == 2
    assert list(tmp_path.iterdir()) == []


def test_signal_recovery_covers_truth_and_economic_scenarios(tmp_path):
    benchmark = ResearchBenchmark(MANIFEST, work_dir=tmp_path)

    results = benchmark.run_signal_recovery(repeats=2)

    assert len(results) == len(load_benchmark_manifest(MANIFEST)["signal_scenarios"])
    for result in results:
        assert 0.0 <= result["power"] <= 1.0
        assert 0.0 <= result["direction_accuracy"] <= 1.0
        assert 0.0 <= result["oos_sign_consistency"] <= 1.0
        assert result["n_decisions"] == 40
        assert math.isfinite(result["true_signal_net_utility_mean"])
    assert any(result["kind"] == "cost_sensitive" for result in results)
    assert any(result["kind"] == "decay" for result in results)
    redundant = next(
        result for result in results if result["kind"] == "redundant"
    )
    assert redundant["redundant_detection_opportunities"] == 2
    assert 0.0 <= redundant["redundant_detection_rate"] <= 1.0
    assert redundant["null_candidates_per_replicate"] == 18


def test_cross_run_ast_deduplication_reuses_negative_results(
    tmp_path, monkeypatch,
):
    benchmark = ResearchBenchmark(MANIFEST, work_dir=tmp_path)
    from quant.research.global_ledger import GlobalResearchLedger

    real_replay = GlobalResearchLedger.replay
    replay_calls = 0

    def observed_replay(self, **kwargs):
        nonlocal replay_calls
        replay_calls += 1
        return real_replay(self, **kwargs)

    monkeypatch.setattr(GlobalResearchLedger, "replay", observed_replay)

    result = benchmark.run_deduplication()

    assert result["requests"] == 48
    assert result["metric_computations"] == 12
    assert result["reused_requests"] == 36
    assert result["duplicate_evaluation_elimination_rate"] == pytest.approx(0.75)
    assert result["negative_result_reuse_rate"] == pytest.approx(0.75)
    assert result["persisted_evaluations"] == 12
    assert result["persisted_observations"] == 48
    assert result["lookup_count"] == 48
    assert replay_calls == 48
    assert result["reuse_source"] == "global_ledger_replay"


def test_pit_contract_rejects_future_revisions_and_missing_time():
    manifest = load_benchmark_manifest(MANIFEST)

    result = evaluate_pit_records(
        manifest["pit_records"], manifest["pit_decision_times"],
    )

    assert result["future_data_count"] == 0
    assert result["naive_future_data_count"] > 0
    assert result["event_version_accuracy"] == pytest.approx(1.0)
    assert result["missing_time_rejections"] == 1
    assert result["duplicate_version_eliminations"] >= 1
    assert result["implementation"] == "production_pit_store"


def test_gp_and_random_baselines_have_actual_evaluation_costs(tmp_path):
    benchmark = ResearchBenchmark(MANIFEST, work_dir=tmp_path)

    result = benchmark.run_search_baselines()

    assert result["gp_v2"]["n_evaluations"] > 0
    assert result["random_initial_population"]["n_evaluations"] > 0
    assert result["gp_v2"]["configured_evaluation_budget"] == (
        result["random_initial_population"]["configured_evaluation_budget"]
    )
    assert result["gp_v2"]["n_evaluations"] == (
        result["random_initial_population"]["n_evaluations"]
    )
    for name in ("gp_v2", "random_initial_population"):
        assert result[name]["n_evaluations"] <= (
            result[name]["configured_evaluation_budget"]
        )
        assert math.isfinite(result[name]["best_icir"])
        assert math.isfinite(result[name]["net_utility"])
        assert result[name]["runtime_seconds"] > 0
        assert result[name]["peak_traced_mb"] >= 0
    assert result["random_initial_population"]["selection"] == (
        "independent_random_expression_population"
    )


@pytest.mark.parametrize("suite", ["statistical", "core"])
def test_deterministic_summary_excludes_timing_and_separates_history(
    tmp_path, suite,
):
    first = ResearchBenchmark(MANIFEST, work_dir=tmp_path / "first").run(
        suite=suite, null_repeats=6, signal_repeats=2,
    )
    second = ResearchBenchmark(MANIFEST, work_dir=tmp_path / "second").run(
        suite=suite, null_repeats=6, signal_repeats=2,
    )

    assert first["summary"] == second["summary"]
    assert first["summary_sha256"] == second["summary_sha256"]
    assert "runtime_seconds" not in first["summary"]
    assert first["historical_snapshot"] == {
        "status": "not_provided",
        "results": [],
    }
    assert first["acceptance"]["production_active_approved"] is False


def test_core_summary_including_real_gp_is_deterministic(tmp_path):
    first = ResearchBenchmark(MANIFEST, work_dir=tmp_path / "first").run(
        suite="core", null_repeats=2, signal_repeats=1,
    )
    second = ResearchBenchmark(MANIFEST, work_dir=tmp_path / "second").run(
        suite="core", null_repeats=2, signal_repeats=1,
    )

    assert first["summary"] == second["summary"]
    assert first["summary_sha256"] == second["summary_sha256"]
    assert first["acceptance"]["search_baselines_executed"] is True


def test_manifest_truth_tampering_fails_before_any_benchmark(tmp_path):
    payload = load_benchmark_manifest(MANIFEST)
    payload["signal_scenarios"][0]["strength"] = 0.9
    manifest_path = tmp_path / "tampered.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    work_dir = tmp_path / "must-not-run"
    benchmark = ResearchBenchmark(manifest_path, work_dir=work_dir)

    with pytest.raises(ValueError, match="no longer matches"):
        benchmark.run(suite="statistical", null_repeats=1, signal_repeats=1)
    assert not work_dir.exists()


def test_cli_writes_failed_statistical_report_without_success(tmp_path):
    from scripts.bench_research_program import main

    snapshot = _make_immutable_snapshot(tmp_path)
    output = tmp_path / "benchmark.json"
    exit_code = main([
        "--suite", "statistical",
        "--null-repeats", "4",
        "--signal-repeats", "1",
        "--historical-snapshot", str(snapshot),
        "--output", str(output),
    ])

    assert exit_code == 2
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["suite"] == "statistical"
    assert payload["synthetic"]["null"]["n_sequences"] == 4
    assert payload["acceptance"]["minimum_null_repeats_met"] is False
    assert payload["historical_snapshot"]["status"] == "evaluated"


def test_historical_summary_is_deterministic(tmp_path):
    snapshot = _make_immutable_snapshot(tmp_path)
    first = ResearchBenchmark(MANIFEST, work_dir=tmp_path / "first").run(
        suite="statistical",
        null_repeats=1,
        signal_repeats=1,
        historical_snapshot=snapshot,
    )
    second = ResearchBenchmark(MANIFEST, work_dir=tmp_path / "second").run(
        suite="statistical",
        null_repeats=1,
        signal_repeats=1,
        historical_snapshot=snapshot,
    )

    assert first["historical_snapshot"]["status"] == "evaluated"
    assert first["acceptance"]["historical_snapshot_evaluated"] is True
    assert first["summary"] == second["summary"]
    assert first["summary_sha256"] == second["summary_sha256"]


def test_historical_snapshot_uses_production_metrics_and_sequential_ledger(
    tmp_path,
):
    snapshot = _make_immutable_snapshot(tmp_path)
    benchmark = ResearchBenchmark(MANIFEST, work_dir=tmp_path / "work")

    result = benchmark.run_historical_snapshot(snapshot)

    assert result["status"] == "evaluated"
    assert result["n_assets"] == 12
    assert result["n_dates"] == 80
    assert len(result["results"]) == 4
    assert result["unexpected_statuses"] == {}
    assert all(item["n_periods"] > 0 for item in result["results"])
    assert all(
        item["decision"]["status"] in {"accepted", "rejected"}
        for item in result["results"]
    )


def test_historical_snapshot_tampering_fails_before_evaluation(tmp_path):
    snapshot = _make_immutable_snapshot(tmp_path)
    market = snapshot / "market" / "daily.csv"
    market.write_text(
        market.read_text(encoding="utf-8").replace("TEST-00", "TEST-99"),
        encoding="utf-8",
    )
    benchmark = ResearchBenchmark(MANIFEST, work_dir=tmp_path / "must-not-run")

    with pytest.raises(SnapshotIntegrityError, match="checksum"):
        benchmark.run_historical_snapshot(snapshot)
    assert not (tmp_path / "must-not-run").exists()
