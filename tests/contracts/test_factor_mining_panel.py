"""Contracts for immutable-snapshot GP v2 factor mining."""

from __future__ import annotations

import csv
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deploy import http_factor_post_routes as routes
from quant.common.errors import SnapshotIntegrityError
from quant.data.snapshot import SnapshotLoader, SnapshotManager
from quant.factors.mining.factor_library.auto_mining import (
    AutoMiningPipeline,
    MiningConfig,
    MiningTask,
)
from quant.factors.mining.gp_v2.search.gp_v2_search import GPv2Config
from quant.factors.mining.gp_v2.unified_search import GPv2UnifiedSearch
from quant.services.factor_mining import MiningTaskManager

SYMBOLS = ["000001", "600000", "600519"]
SNAPSHOT_SYMBOLS = [f"S{index:02d}" for index in range(12)]
RAW_FIELDS = ("open", "high", "low", "close", "volume", "vwap", "turnover")


def _request(**overrides):
    payload = {
        "engine": "gp_v2",
        "symbols": SNAPSHOT_SYMBOLS,
        "snapshot_id": "SNAP-MINING-001",
        "as_of": "2024-03-26",
        "universe_id": "TEST-UNIVERSE-V1",
        "days": 120,
        "forward_days": 1,
        "random_state": 17,
    }
    payload.update(overrides)
    return payload


def _make_snapshot(
    tmp_path: Path,
    *,
    periods: int = 70,
    missing_field: str | None = None,
    security_symbols: list[str] | None = None,
) -> tuple[Path, str]:
    source = tmp_path / "source"
    market = source / "market"
    meta = source / "meta"
    market.mkdir(parents=True)
    meta.mkdir()
    dates = pd.bdate_range("2024-01-02", periods=periods)
    fields = [field for field in RAW_FIELDS if field != missing_field]
    with (market / "daily.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "code", *fields])
        writer.writeheader()
        for day_index, day in enumerate(dates):
            for asset_index, symbol in enumerate(SNAPSHOT_SYMBOLS):
                close = 10.0 + asset_index * 5 + day_index * 0.1
                row = {
                    "date": day.date().isoformat(),
                    "code": symbol,
                    "open": close - 0.05,
                    "high": close + 0.2,
                    "low": close - 0.2,
                    "close": close,
                    "volume": 1000 + day_index * 10 + asset_index,
                    "vwap": close + 0.03,
                    "turnover": 0.01 + asset_index * 0.001,
                }
                writer.writerow(
                    {
                        key: value
                        for key, value in row.items()
                        if key in ("date", "code", *fields)
                    }
                )
    with (meta / "security.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["code", "name", "listing_date", "delisting_date", "exchange"],
        )
        writer.writeheader()
        for symbol in (
            security_symbols if security_symbols is not None else SNAPSHOT_SYMBOLS
        ):
            writer.writerow({"code": symbol, "name": symbol})

    snapshot_id = "SNAP-MINING-001"
    root = tmp_path / "snapshots"
    SnapshotManager(root=root).create(
        snapshot_id=snapshot_id,
        source_dir=source,
        dataset_name="mining-contract",
        dataset_version="v1",
        effective_start=dates[0].date().isoformat(),
        effective_end=dates[-1].date().isoformat(),
    )
    return root, dates[-1].date().isoformat()


def _validated_snapshot_request(tmp_path: Path, **overrides):
    root, as_of = _make_snapshot(tmp_path)
    request = routes.FactorPostRouteMixin._validate_factor_mining_request(
        _request(as_of=as_of, **overrides)
    )
    return root, request


def test_snapshot_request_requires_complete_safe_identity():
    validated = routes.FactorPostRouteMixin._validate_factor_mining_request(_request())
    assert validated["snapshot_id"] == "SNAP-MINING-001"
    assert validated["as_of"] == "2024-03-26"
    assert validated["universe_id"] == "TEST-UNIVERSE-V1"
    assert validated["random_state"] == 17
    assert validated["use_panel_ic"] is True

    for overrides in (
        {"snapshot_id": None},
        {"as_of": None},
        {"universe_id": ""},
        {"snapshot_id": "../outside"},
        {"snapshot_id": "", "as_of": "", "universe_id": ""},
        {"snapshot_id": "SNAP-1", "engine": "legacy"},
        {"symbols": SYMBOLS},
        {"as_of": "03/26/2024"},
        {"as_of": (date.today() + timedelta(days=1)).isoformat()},
    ):
        with pytest.raises(ValueError):
            routes.FactorPostRouteMixin._validate_factor_mining_request(
                _request(**overrides)
            )


def test_network_gp_path_does_not_globally_enable_panel_ic():
    validated = routes.FactorPostRouteMixin._validate_factor_mining_request(
        {
            "engine": "gp_v2",
            "symbols": SYMBOLS,
        }
    )
    config = routes.FactorPostRouteMixin._gp_v2_config(validated)
    assert validated["use_panel_ic"] is False
    assert config.use_panel_ic is False


def test_snapshot_loader_preserves_raw_vwap_and_turnover(tmp_path):
    root, _ = _make_snapshot(tmp_path)
    bars = SnapshotLoader(root=root).load_market_data(
        "SNAP-MINING-001", required_fields=RAW_FIELDS
    )
    assert {"vwap", "turnover"} <= set(bars[0])
    assert bars[0]["vwap"] == pytest.approx(10.03)
    assert bars[0]["turnover"] == pytest.approx(0.01)


def test_snapshot_loader_strict_fields_fail_instead_of_defaulting(tmp_path):
    for missing in RAW_FIELDS:
        case_dir = tmp_path / missing
        root, _ = _make_snapshot(case_dir, missing_field=missing)
        with pytest.raises(ValueError, match=missing):
            SnapshotLoader(root=root).load_market_data(
                "SNAP-MINING-001", required_fields=RAW_FIELDS
            )


def test_snapshot_panel_contains_seven_aligned_raw_frames(tmp_path):
    root, request = _validated_snapshot_request(tmp_path)
    import quant.data.snapshot as snapshot_module

    original_root = snapshot_module.DEFAULT_SNAPSHOT_ROOT
    snapshot_module.DEFAULT_SNAPSHOT_ROOT = root
    try:
        panel, forward_returns, error = routes.FactorPostRouteMixin._load_mining_panel(
            request
        )
    finally:
        snapshot_module.DEFAULT_SNAPSHOT_ROOT = original_root

    assert error is None
    assert set(panel) == set(RAW_FIELDS)
    assert all(
        frame.equals(panel["close"])
        or (
            frame.index.equals(panel["close"].index)
            and frame.columns.equals(panel["close"].columns)
        )
        for frame in panel.values()
    )
    assert forward_returns.index.equals(panel["close"].index)
    assert panel["vwap"].iloc[0, 0] == pytest.approx(10.03)
    provenance = request["data_provenance"]
    assert provenance["validation_mode"] == "panel_rank_ic"
    assert provenance["raw_fields"] == list(RAW_FIELDS)
    assert len(provenance["universe_version"]) == 64
    assert provenance["universe_membership_hash"] == provenance["universe_version"]
    assert len(provenance["data_fingerprint"]) == 64


def test_snapshot_panel_rejects_future_rows(tmp_path):
    root, request = _validated_snapshot_request(tmp_path)
    request["as_of"] = "2024-01-02"
    import quant.data.snapshot as snapshot_module

    original_root = snapshot_module.DEFAULT_SNAPSHOT_ROOT
    snapshot_module.DEFAULT_SNAPSHOT_ROOT = root
    try:
        with pytest.raises(ValueError, match="as_of"):
            routes.FactorPostRouteMixin._load_mining_panel(request)
    finally:
        snapshot_module.DEFAULT_SNAPSHOT_ROOT = original_root


def test_snapshot_manifest_cannot_redirect_reads_outside_root(tmp_path):
    root, _ = _make_snapshot(tmp_path)
    manifest_path = root / "SNAP-MINING-001" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["snapshot_id"] = "../outside"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SnapshotIntegrityError, match="snapshot_id"):
        SnapshotLoader(root=root).load("SNAP-MINING-001")
    with pytest.raises(SnapshotIntegrityError, match="snapshot_id"):
        SnapshotLoader(root=root).load_market_data("../outside")


def test_snapshot_panel_rejects_staggered_symbol_calendars(tmp_path):
    root, request = _validated_snapshot_request(tmp_path)
    monkeypatch_root = SnapshotLoader(root=root)
    rows = monkeypatch_root.load_market_data(
        request["snapshot_id"], required_fields=RAW_FIELDS
    )
    bars = {symbol: [] for symbol in SNAPSHOT_SYMBOLS}
    for row in rows:
        bars[row["code"]].append(row)
    bars[SNAPSHOT_SYMBOLS[0]].pop(1)

    with pytest.raises(ValueError, match="交易日"):
        routes.FactorPostRouteMixin._build_factor_mining_panel(
            bars, 1, require_raw=True, as_of=request["as_of"]
        )


def test_snapshot_universe_membership_is_verified_and_hashed(tmp_path):
    root, as_of = _make_snapshot(tmp_path, security_symbols=SNAPSHOT_SYMBOLS[1:])
    request = routes.FactorPostRouteMixin._validate_factor_mining_request(
        _request(as_of=as_of)
    )
    import quant.data.snapshot as snapshot_module

    original_root = snapshot_module.DEFAULT_SNAPSHOT_ROOT
    snapshot_module.DEFAULT_SNAPSHOT_ROOT = root
    try:
        with pytest.raises(ValueError, match="股票池"):
            routes.FactorPostRouteMixin._load_mining_panel(request)
    finally:
        snapshot_module.DEFAULT_SNAPSHOT_ROOT = original_root


def test_snapshot_panel_fingerprint_and_checkpoint_are_reproducible(tmp_path):
    root, request = _validated_snapshot_request(tmp_path)
    import quant.data.snapshot as snapshot_module

    original_root = snapshot_module.DEFAULT_SNAPSHOT_ROOT
    snapshot_module.DEFAULT_SNAPSHOT_ROOT = root
    try:
        routes.FactorPostRouteMixin._load_mining_panel(request)
        first = dict(request["data_provenance"])
        request.pop("data_provenance")
        routes.FactorPostRouteMixin._load_mining_panel(request)
        second = dict(request["data_provenance"])
    finally:
        snapshot_module.DEFAULT_SNAPSHOT_ROOT = original_root

    assert first == second
    config = routes.FactorPostRouteMixin._gp_v2_config(request)
    assert config.use_panel_ic is True
    assert config.random_state == 17
    task = MiningTask(config=config, metadata={"data_provenance": first})
    same_task = MiningTask(config=config, metadata={"data_provenance": second})
    other_task = MiningTask(
        config=config,
        metadata={"data_provenance": {**second, "data_fingerprint": "0" * 64}},
    )
    assert AutoMiningPipeline._run_signature(task) == AutoMiningPipeline._run_signature(
        same_task
    )
    assert AutoMiningPipeline._run_signature(task) != AutoMiningPipeline._run_signature(
        other_task
    )
    different_holdout = MiningTask(
        config=MiningConfig(**{**config.to_dict(), "holdout_fraction": 0.2}),
        metadata={"data_provenance": first},
    )
    assert AutoMiningPipeline._run_signature(task) != AutoMiningPipeline._run_signature(
        different_holdout
    )


def test_final_holdout_prices_cannot_change_development_labels(tmp_path, monkeypatch):
    root, as_of = _make_snapshot(tmp_path, periods=80)
    request = routes.FactorPostRouteMixin._validate_factor_mining_request(
        _request(as_of=as_of)
    )
    monkeypatch.setattr("quant.data.snapshot.DEFAULT_SNAPSHOT_ROOT", root)
    panel, forward_returns, error = routes.FactorPostRouteMixin._load_mining_panel(
        request
    )
    assert error is None
    config = routes.FactorPostRouteMixin._gp_v2_config(
        {**request, "holdout_fraction": 0.2}
    )
    pipeline = AutoMiningPipeline(
        MiningConfig(
            **{
                **config.to_dict(),
                "db_path": str(tmp_path / "holdout.db"),
                "results_dir": str(tmp_path / "holdout-results"),
                "enable_checkpoint": False,
            }
        )
    )
    try:
        baseline = pipeline.create_task(panel, forward_returns, pipeline.config)
        pipeline._split_final_holdout(baseline)
        split = len(panel["close"]) - len(baseline.holdout_panel["close"])
        changed_panel = {name: frame.copy() for name, frame in panel.items()}
        changed_panel["close"].iloc[split:] += 1000.0
        changed_returns = (
            changed_panel["close"]
            .pct_change(request["forward_days"])
            .shift(-request["forward_days"])
        )
        changed = pipeline.create_task(changed_panel, changed_returns, pipeline.config)
        pipeline._split_final_holdout(changed)

        for field in RAW_FIELDS:
            pd.testing.assert_frame_equal(baseline.panel[field], changed.panel[field])
        pd.testing.assert_frame_equal(baseline.forward_returns, changed.forward_returns)
        assert (
            baseline.forward_returns.iloc[-request["forward_days"] :].isna().all().all()
        )
        assert baseline.metadata["final_holdout"]["boundary_purged_labels"] == 1
    finally:
        pipeline.close()


def test_concurrent_gp_searches_isolate_and_restore_random_state(tmp_path, monkeypatch):
    root, request = _validated_snapshot_request(tmp_path)
    monkeypatch.setattr("quant.data.snapshot.DEFAULT_SNAPSHOT_ROOT", root)
    panel, forward_returns, error = routes.FactorPostRouteMixin._load_mining_panel(
        request
    )
    assert error is None

    def run(seed, barrier=None):
        config = GPv2Config(
            population_size=6,
            max_generations=1,
            max_depth=2,
            min_depth=1,
            n_jobs=1,
            resume_from_checkpoint=False,
            use_environmental_selection=False,
            use_panel_ic=True,
        )
        search = GPv2UnifiedSearch(
            panel=panel,
            forward_returns=forward_returns,
            random_state=seed,
            gp_config=config,
        )
        if barrier is not None:
            barrier.wait(timeout=5)
        history = search.search()
        return [(item.expression, item.fitness) for item in history.results]

    expected = {seed: run(seed) for seed in (11, 29)}
    random.seed(101)
    np.random.seed(101)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    barrier = threading.Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {seed: executor.submit(run, seed, barrier) for seed in (11, 29)}
        actual = {seed: future.result(timeout=30) for seed, future in futures.items()}

    assert actual == expected
    assert random.getstate() == python_state
    restored_numpy = np.random.get_state()
    assert restored_numpy[0] == numpy_state[0]
    np.testing.assert_array_equal(restored_numpy[1], numpy_state[1])
    assert restored_numpy[2:] == numpy_state[2:]


class _EmptyStorage:
    def list_factors(self, limit=500):
        del limit
        return []


class _PipelineProbe:
    instances = []

    def __init__(self, config):
        self.config = config
        self.storage = _EmptyStorage()
        self.progress_callback = None
        self.created_task = None
        self.__class__.instances.append(self)

    def create_task(self, panel, forward_returns, config):
        self.created_task = MiningTask(
            config=config, panel=panel, forward_returns=forward_returns
        )
        return self.created_task

    def run_task(self, task_id):
        del task_id
        self.created_task.status = "completed"
        return self.created_task

    def close(self):
        pass


def test_sync_snapshot_run_returns_provenance_and_panel_mode(tmp_path, monkeypatch):
    root, request = _validated_snapshot_request(tmp_path)
    monkeypatch.setattr("quant.data.snapshot.DEFAULT_SNAPSHOT_ROOT", root)
    panel, forward_returns, error = routes.FactorPostRouteMixin._load_mining_panel(
        request
    )
    assert error is None
    _PipelineProbe.instances.clear()
    import quant.factors.mining as mining_package

    monkeypatch.setattr(mining_package, "AutoMiningPipeline", _PipelineProbe)

    response = routes.FactorPostRouteMixin()._run_gp_v2_mining(
        panel, forward_returns, request
    )

    assert response["validation_mode"] == "panel_rank_ic"
    assert response["data_provenance"] == request["data_provenance"]
    assert response["random_state"] == 17
    assert _PipelineProbe.instances[0].config.use_panel_ic is True


def test_async_snapshot_task_persists_the_result_fingerprint(tmp_path, monkeypatch):
    root, request = _validated_snapshot_request(tmp_path)
    monkeypatch.setattr("quant.data.snapshot.DEFAULT_SNAPSHOT_ROOT", root)
    manager = MiningTaskManager(storage_path=tmp_path / "tasks.json")
    monkeypatch.setattr(routes, "get_default_task_manager", lambda: manager)
    _PipelineProbe.instances.clear()
    import quant.factors.mining as mining_package

    monkeypatch.setattr(mining_package, "AutoMiningPipeline", _PipelineProbe)

    task_id = routes.FactorPostRouteMixin()._submit_gp_v2_async(request)
    deadline = time.time() + 5
    task = manager.get_task(task_id)
    while time.time() < deadline and task.status not in ("completed", "failed"):
        time.sleep(0.02)
        task = manager.get_task(task_id)

    assert task.status == "completed", task.error
    assert [event["stage"] for event in task.stage_history] == [
        "queued",
        "data_fetch",
        "search",
        "persist",
        "completed",
    ]
    provenance = task.result["data_provenance"]
    assert task.result["validation_mode"] == "panel_rank_ic"
    assert task.input_params["data_provenance"] == provenance
    assert task.input_params["symbols"] == SNAPSHOT_SYMBOLS
    persisted = json.loads((tmp_path / "tasks.json").read_text(encoding="utf-8"))
    assert persisted[task_id]["input_params"]["data_provenance"] == provenance
    assert persisted[task_id]["result"]["data_provenance"] == provenance


@pytest.mark.slow
@pytest.mark.integration
def test_real_snapshot_sync_and_async_gp_runs_are_reproducible(tmp_path, monkeypatch):
    """Exercise the actual GP pipeline, not a provider or pipeline substitute."""
    root, as_of = _make_snapshot(tmp_path)
    monkeypatch.setattr("quant.data.snapshot.DEFAULT_SNAPSHOT_ROOT", root)
    manager = MiningTaskManager(storage_path=tmp_path / "tasks.json")
    monkeypatch.setattr(routes, "get_default_task_manager", lambda: manager)
    original_config = routes.FactorPostRouteMixin._gp_v2_config
    run_count = 0

    def isolated_config(request):
        nonlocal run_count
        config = original_config(request)
        config.db_path = str(tmp_path / f"factors_{run_count}.db")
        config.results_dir = str(tmp_path / f"results_{run_count}")
        config.enable_checkpoint = False
        config.resume = False
        config.extended_metrics = False
        run_count += 1
        return config

    monkeypatch.setattr(
        routes.FactorPostRouteMixin, "_gp_v2_config", staticmethod(isolated_config)
    )
    request = _request(
        as_of=as_of,
        population_size=20,
        max_generations=5,
        max_depth=2,
        n_jobs=1,
        max_factors=2,
    )

    class ApiHandler(routes.FactorPostRouteMixin):
        def _json(self, payload, code=200):
            del code
            return payload

        def _err(self, code, message):
            return {"ok": False, "http_status": code, "error": message}

    handler = ApiHandler()
    sync_response = handler.mine_factors(request)
    assert sync_response["ok"] is True
    assert sync_response["validation_mode"] == "panel_rank_ic"

    submission = handler.mine_factors({**request, "async": True})
    assert submission["ok"] is True
    task_id = submission["task_id"]
    deadline = time.time() + 120
    task = manager.get_task(task_id)
    while time.time() < deadline and task.status not in ("completed", "failed"):
        time.sleep(0.05)
        task = manager.get_task(task_id)
    assert task.status == "completed", task.error
    assert task.result["validation_mode"] == "panel_rank_ic"
    assert (
        task.result["data_provenance"]["data_fingerprint"]
        == sync_response["data_provenance"]["data_fingerprint"]
    )

    manifests = []
    for index in range(2):
        paths = list((tmp_path / f"results_{index}").glob("task_*.json"))
        assert len(paths) == 1
        manifests.append(json.loads(paths[0].read_text(encoding="utf-8")))
    for manifest in manifests:
        assert manifest["status"] == "completed"
        assert manifest["config"]["use_panel_ic"] is True
        assert manifest["config"]["random_state"] == 17
        ledger = manifest["metadata"]["trial_ledger"]
        assert ledger["n_trials"] > 0
        assert ledger["trials"]
        assert {trial["parameters"]["metric"] for trial in ledger["trials"]} == {
            "panel_rank_ic"
        }
        assert (
            manifest["metadata"]["data_provenance"]["data_fingerprint"]
            == sync_response["data_provenance"]["data_fingerprint"]
        )
    assert manifests[0]["discovered_factors"] == manifests[1]["discovered_factors"]

    artifact_dir = os.environ.get("VIBE_FACTOR_MINING_SMOKE_DIR")
    if artifact_dir:
        output = Path(artifact_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "sync_task.json").write_text(
            json.dumps(manifests[0], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output / "async_task.json").write_text(
            json.dumps(manifests[1], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "sync_response": sync_response,
                    "async_http_task_id": task_id,
                    "async_input_params": task.input_params,
                    "reproducible_expressions": manifests[0]["discovered_factors"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


def test_tdx_mining_panel_loads_when_vipdoc_present():
    """Live vipdoc smoke: default data_source=tdx builds a usable close panel."""
    from quant.data.providers.tdx_local import TdxLocalProvider

    provider = TdxLocalProvider()
    if not provider.is_available():
        pytest.skip(f"vipdoc missing: {provider.vipdoc}")

    request = routes.FactorPostRouteMixin._validate_factor_mining_request(
        {
            "engine": "legacy",
            "symbols": SYMBOLS,
            "days": 365,
            "forward_days": 5,
            "data_source": "tdx",
        }
    )
    assert request["data_source"] == "tdx"
    panel, forward_returns, error = routes.FactorPostRouteMixin._load_mining_panel(
        request
    )
    assert error is None
    assert "close" in panel and "volume" in panel
    assert len(panel["close"]) >= 65
    assert forward_returns.shape == panel["close"].shape
    assert request["data_provenance"]["source"] == "tdx_local"
    assert request["data_provenance"]["adjust"] == "none"
