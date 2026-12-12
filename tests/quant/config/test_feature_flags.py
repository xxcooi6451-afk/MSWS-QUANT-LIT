"""Feature-flag contracts for plan 5.4 (no code change to switch features)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from quant.config import settings
from quant.config.feature_flags import (
    FLAG_REGISTRY,
    FlagSpec,
    describe_flags,
    env_var_for,
    file_flags,
    flag,
    get_spec,
    is_enabled_in_rollout,
    parse_bool,
    reload_flags,
)


@pytest.fixture()
def flags_dir():
    root = Path(__file__).resolve().parent / "_flags_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


# -- settings fallback -------------------------------------------------------


def test_settings_import_works_without_pydantic_settings():
    # Regression: pydantic v2 removed BaseSettings; importing the package used
    # to raise ModuleNotFoundError/ PydanticImportError.
    assert isinstance(settings.APP_ENV, str)
    assert isinstance(settings.DEBUG, bool)


# -- resolution order --------------------------------------------------------


def test_registry_defaults_are_used(monkeypatch):
    for spec in FLAG_REGISTRY.values():
        monkeypatch.delenv(env_var_for(spec.name), raising=False)
        assert flag(spec.name) is spec.default


def test_env_override_beats_default(monkeypatch):
    monkeypatch.setenv(env_var_for("decision.risk_veto"), "0")
    assert flag("decision.risk_veto") is False
    monkeypatch.setenv(env_var_for("decision.risk_veto"), "true")
    assert flag("decision.risk_veto") is True


def test_explicit_override_beats_env(monkeypatch):
    monkeypatch.setenv(env_var_for("decision.risk_veto"), "0")
    assert flag("decision.risk_veto", override=True) is True


def test_invalid_env_value_raises(monkeypatch):
    monkeypatch.setenv(env_var_for("decision.risk_veto"), "maybe")
    with pytest.raises(ValueError):
        flag("decision.risk_veto")


def test_unknown_flag_raises_keyerror():
    with pytest.raises(KeyError):
        flag("does.not.exist")
    with pytest.raises(KeyError):
        get_spec("does.not.exist")


def test_config_file_used_when_env_absent(flags_dir, monkeypatch):
    monkeypatch.delenv("VIBE_FLAGS_FILE", raising=False)
    monkeypatch.delenv(env_var_for("decision.risk_veto"), raising=False)
    path = flags_dir / "flags.json"
    path.write_text(
        json.dumps({"flags": {"decision.risk_veto": False}}), encoding="utf-8"
    )
    reload_flags()
    assert file_flags(path) == {"decision.risk_veto": False}
    assert flag("decision.risk_veto", config_path=path) is False


def test_env_beats_config_file(flags_dir, monkeypatch):
    path = flags_dir / "flags2.json"
    path.write_text(
        json.dumps({"flags": {"decision.risk_veto": False}}), encoding="utf-8"
    )
    monkeypatch.setenv(env_var_for("decision.risk_veto"), "1")
    assert flag("decision.risk_veto", config_path=path) is True


def test_corrupt_config_file_is_ignored(flags_dir):
    path = flags_dir / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    reload_flags()
    assert file_flags(path) == {}
    assert flag("decision.risk_veto", config_path=path) is True  # default


def test_parse_bool_accepts_common_forms():
    for truthy in (True, 1, "1", "true", "YES", "on", "enabled"):
        assert parse_bool(truthy) is True
    for falsy in (False, 0, "0", "false", "NO", "off", "disabled"):
        assert parse_bool(falsy) is False
    with pytest.raises(ValueError):
        parse_bool("perhaps")


# -- 灰度 rollout ------------------------------------------------------------


def test_rollout_bounds_and_determinism():
    off = FlagSpec("t.off", True, "off", rollout_percent=0)
    full = FlagSpec("t.full", True, "full", rollout_percent=100)
    half = FlagSpec("t.half", True, "half", rollout_percent=50)

    assert is_enabled_in_rollout("t.off", "600519", off) is False
    assert is_enabled_in_rollout("t.full", None, full) is True
    # no subject -> not in rollout
    assert is_enabled_in_rollout("t.half", None, half) is False

    first = is_enabled_in_rollout("t.half", "600519", half)
    assert first is is_enabled_in_rollout("t.half", "600519", half)

    subjects = [f"S{index:04d}" for index in range(1000)]
    share = sum(
        is_enabled_in_rollout("t.half", subject, half) for subject in subjects
    ) / len(subjects)
    assert 0.40 < share < 0.60


def test_flag_applies_rollout_on_top_of_default(monkeypatch):
    spec = FlagSpec("t.rollout", True, "rollout", rollout_percent=100)
    monkeypatch.setitem(FLAG_REGISTRY, "t.rollout", spec)
    monkeypatch.delenv(env_var_for("t.rollout"), raising=False)
    assert flag("t.rollout") is True

    monkeypatch.setenv(env_var_for("t.rollout"), "0")
    assert flag("t.rollout") is False  # disabled globally


def test_describe_flags_exposes_documentation(monkeypatch):
    monkeypatch.setenv(env_var_for("decision.risk_veto"), "0")
    described = {entry["name"]: entry for entry in describe_flags()}
    assert set(described) == set(FLAG_REGISTRY)
    veto = described["decision.risk_veto"]
    assert veto["description"]
    assert veto["env_var"] == env_var_for("decision.risk_veto")
    assert veto["env_set"] is True
    assert veto["effective"] is False
    assert veto["default"] is True


# -- wiring ------------------------------------------------------------------


def test_risk_veto_flag_disables_veto(monkeypatch):
    from quant.selection.signal_fusion import SignalSource, fuse_signals

    sources = [
        SignalSource("market", 0.9, 0.25, 1.0),
        SignalSource("risk", -0.9, 0.20, 1.0, veto=True),
    ]

    monkeypatch.delenv(env_var_for("decision.risk_veto"), raising=False)
    assert fuse_signals("X", sources).action == "avoid"

    monkeypatch.setenv(env_var_for("decision.risk_veto"), "0")
    relaxed = fuse_signals("X", sources)
    assert relaxed.action != "avoid" or "risk veto" not in " ".join(relaxed.notes)
    assert any("disabled" in note for note in relaxed.notes)


def test_mining_flag_skips_auto_proposal(monkeypatch):
    import numpy as np
    import pandas as pd

    from quant.services.advanced_mining.ensemble import EnsembleFactorMiner
    from quant.services.advanced_mining.llm_proposer import (
        FactorProposer,
        ProposalConfig,
    )
    from quant.services.advanced_mining.pipeline import run_advanced_factor_mining

    rng = np.random.default_rng(5)
    dates = pd.date_range("2023-01-02", periods=120, freq="B")
    symbols = [f"S{i}" for i in range(4)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (120, 4)), axis=0)),
        index=dates,
        columns=symbols,
    )
    panel = {
        "close": close,
        "volume": pd.DataFrame(
            rng.lognormal(15, 0.3, (120, 4)), index=dates, columns=symbols
        ),
    }

    captured: dict = {}

    def fake_run_all(self, **kwargs):
        captured.update(kwargs)
        self.results = {}
        return self.results

    monkeypatch.setattr(EnsembleFactorMiner, "run_all", fake_run_all)
    monkeypatch.setenv(env_var_for("mining.auto_propose_seeds"), "0")

    result = run_advanced_factor_mining(
        panel,
        close.pct_change(1).shift(-1),
        methods=["gp"],
        save_results=False,
        apply_fdr=False,
        purged_cv=False,
        proposer=FactorProposer(llm_call=lambda _m: "[]"),
        proposal_config=ProposalConfig(min_icir=0.0),
    )
    assert result["gp_seed_expressions"] == []
    assert "seed_expressions" not in captured["gp"]
