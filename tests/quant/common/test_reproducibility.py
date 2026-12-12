"""Reproducibility contracts for intelligent components (plan 4.4)."""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.common.reproducibility import (
    build_manifest,
    frame_fingerprint,
    load_manifest,
    panel_fingerprint,
    runs_dir,
    save_manifest,
    set_global_seed,
    verify_manifest,
)


@pytest.fixture()
def manifest_dir():
    root = Path(__file__).resolve().parent / "_repro_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"close": [10.0, 11.0], "volume": [100.0, 200.0]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02"]),
    )


# -- fingerprints ------------------------------------------------------------


def test_frame_fingerprint_ignores_column_order():
    frame = _frame()
    reordered = frame[["volume", "close"]]
    assert frame_fingerprint(frame) == frame_fingerprint(reordered)


def test_frame_fingerprint_changes_with_values_and_dtypes():
    frame = _frame()
    changed = frame.copy()
    changed.loc[changed.index[0], "close"] = 99.0
    assert frame_fingerprint(frame) != frame_fingerprint(changed)

    retyped = frame.astype({"close": "float32"})
    assert frame_fingerprint(frame) != frame_fingerprint(retyped)


def test_frame_fingerprint_is_stable_across_calls():
    frame = _frame()
    assert frame_fingerprint(frame) == frame_fingerprint(frame.copy())


def test_frame_fingerprint_rejects_non_frames():
    with pytest.raises(TypeError):
        frame_fingerprint([1, 2, 3])


def test_panel_fingerprint_is_order_independent():
    panel = {"close": _frame(), "volume": _frame()}
    flipped = {"volume": _frame(), "close": _frame()}
    assert panel_fingerprint(panel) == panel_fingerprint(flipped)

    changed = {"close": _frame(), "volume": _frame() * 2}
    assert panel_fingerprint(panel) != panel_fingerprint(changed)


# -- seeding -----------------------------------------------------------------


def test_set_global_seed_makes_python_and_numpy_reproducible():
    set_global_seed(11)
    first = (random.random(), float(np.random.rand()))
    set_global_seed(11)
    second = (random.random(), float(np.random.rand()))
    assert first == second

    set_global_seed(12)
    assert (random.random(), float(np.random.rand())) != first


def test_fallback_proposals_are_reproducible_with_seed():
    from quant.services.advanced_mining.llm_proposer import (
        FactorProposer,
        ProposalConfig,
    )

    def boom(_messages):
        raise RuntimeError("no api key")

    config = ProposalConfig(n_candidates=5, random_seed=3)
    first = [p.expression for p in FactorProposer(config, llm_call=boom).propose()]
    second = [p.expression for p in FactorProposer(config, llm_call=boom).propose()]
    other = [
        p.expression
        for p in FactorProposer(
            ProposalConfig(n_candidates=5, random_seed=4), llm_call=boom
        ).propose()
    ]
    assert first == second
    assert first != other


# -- manifests ---------------------------------------------------------------


def test_manifest_fingerprint_ignores_run_id_and_timestamp():
    inputs = {"panel": "abc"}
    left = build_manifest("gp", seed=1, inputs=inputs, params={"generations": 3})
    right = build_manifest("gp", seed=1, inputs=inputs, params={"generations": 3})
    assert left.run_id != right.run_id
    assert left.fingerprint == right.fingerprint


def test_manifest_fingerprint_tracks_seed_inputs_and_params():
    base = build_manifest("gp", seed=1, inputs={"panel": "abc"}, params={"g": 3})
    assert build_manifest("gp", seed=2, inputs={"panel": "abc"}, params={"g": 3}).fingerprint != base.fingerprint
    assert build_manifest("gp", seed=1, inputs={"panel": "xyz"}, params={"g": 3}).fingerprint != base.fingerprint
    assert build_manifest("gp", seed=1, inputs={"panel": "abc"}, params={"g": 4}).fingerprint != base.fingerprint


def test_manifest_fingerprint_excludes_only_declared_output_params():
    left = build_manifest(
        "research",
        seed=1,
        inputs={"panel": "abc"},
        params={"g": 3, "receipt": {"run_id": "run-a"}},
        run_id="run-a",
        fingerprint_exclude_params=("receipt",),
    )
    right = build_manifest(
        "research",
        seed=1,
        inputs={"panel": "abc"},
        params={"g": 3, "receipt": {"run_id": "run-b"}},
        run_id="run-b",
        fingerprint_exclude_params=("receipt",),
    )
    changed_input = build_manifest(
        "research",
        seed=1,
        inputs={"panel": "abc"},
        params={"g": 4, "receipt": {"run_id": "run-c"}},
        run_id="run-c",
        fingerprint_exclude_params=("receipt",),
    )

    assert left.fingerprint == right.fingerprint
    assert left.params["receipt"] == {"run_id": "run-a"}
    assert changed_input.fingerprint != left.fingerprint


def test_manifest_round_trip(manifest_dir):
    manifest = build_manifest(
        "gp",
        seed=7,
        inputs={"panel": "deadbeef"},
        params={"generations": 3},
        model="gpt-4o-mini",
        artifacts=["runs/gp.json"],
    )
    path = save_manifest(manifest, manifest_dir / "nested" / "manifest.json")
    assert path.exists()

    loaded = load_manifest(path)
    assert loaded.component == "gp"
    assert loaded.seed == 7
    assert loaded.inputs == {"panel": "deadbeef"}
    assert loaded.params == {"generations": 3}
    assert loaded.model == "gpt-4o-mini"
    assert loaded.fingerprint == manifest.fingerprint


def test_verify_manifest_reports_mismatches(manifest_dir):
    manifest = build_manifest("gp", seed=7, inputs={"panel": "abc"}, params={"g": 3})
    assert verify_manifest(manifest, seed=7, inputs={"panel": "abc"}, params={"g": 3}) == []

    problems = verify_manifest(
        manifest, seed=8, inputs={"panel": "xyz", "extra": "1"}, params={"g": 4}
    )
    assert any("seed mismatch" in p for p in problems)
    assert any("fingerprint mismatch for panel" in p for p in problems)
    assert any("input not recorded: extra" in p for p in problems)
    assert any("param mismatch for g" in p for p in problems)


def test_runs_dir_resolution(manifest_dir, monkeypatch):
    monkeypatch.setenv("VIBE_RUNS_DIR", str(manifest_dir / "env_runs"))
    assert runs_dir() == manifest_dir / "env_runs"
    assert runs_dir(manifest_dir / "explicit") == manifest_dir / "explicit"


# -- pipeline wiring ---------------------------------------------------------


def _panel(n: int = 80, seed: int = 5):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    symbols = [f"S{i}" for i in range(4)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 4)), axis=0)),
        index=dates,
        columns=symbols,
    )
    return {
        "close": close,
        "volume": pd.DataFrame(
            rng.lognormal(15, 0.3, (n, 4)), index=dates, columns=symbols
        ),
    }


def test_pipeline_writes_verifiable_run_manifest(monkeypatch, manifest_dir):
    from quant.services.advanced_mining.ensemble import EnsembleFactorMiner
    from quant.services.advanced_mining.pipeline import run_advanced_factor_mining

    def fake_run_all(self, **kwargs):
        self.results = {}
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)

    panel = _panel()
    returns = panel["close"].pct_change(1).shift(-1)
    path = manifest_dir / "mining.json"
    result = run_advanced_factor_mining(
        panel,
        returns,
        methods=["gp"],
        save_results=False,
        apply_fdr=False,
        purged_cv=False,
        seed=13,
        run_manifest_path=path,
    )

    assert result["run_manifest"]["seed"] == 13
    assert result["run_manifest"]["path"] == str(path)
    manifest = load_manifest(path)
    assert manifest.component == "advanced_mining"
    assert manifest.inputs["panel"] == panel_fingerprint(panel)
    assert manifest.inputs["forward_returns"] == frame_fingerprint(returns)
    assert verify_manifest(manifest, seed=13, inputs={"panel": panel_fingerprint(panel)}) == []

    other_panel = _panel(seed=6)
    problems = verify_manifest(
        manifest, inputs={"panel": panel_fingerprint(other_panel)}
    )
    assert any("fingerprint mismatch for panel" in p for p in problems)
