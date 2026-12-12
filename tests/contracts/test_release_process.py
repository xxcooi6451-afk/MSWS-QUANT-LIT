"""Release + environment layering contracts (plan 7.2)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.release.prepare_release import (
    _git_tag_command,
    build_release_plan,
    has_changelog_entry,
    version_consistency,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "release" / "prepare_release.py"
CURRENT_VERSION = "v13.0.0"


@pytest.fixture()
def fake_repo():
    root = Path(__file__).resolve().parent / "_release_tmp"
    if root.exists():
        shutil.rmtree(root)
    (root / "quant").mkdir(parents=True)
    (root / "helm" / "vibe-trading").mkdir(parents=True)
    for env_name in ("dev", "staging", "prod"):
        (root / "k8s" / "overlays" / env_name).mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (root / "quant" / "__init__.py").write_text(
        '__version__ = "13.0.0"\n', encoding="utf-8"
    )
    (root / "helm" / "vibe-trading" / "Chart.yaml").write_text(
        'version: 0.1.0\nappVersion: "13.0.0"\n', encoding="utf-8"
    )
    (root / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n## [13.0.0] - 2026-11-10\n\n- done\n",
        encoding="utf-8",
    )
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _run(*args: str, cwd: Path = ROOT):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


# -- real repository ---------------------------------------------------------


def test_release_plan_for_current_version_is_ready():
    plan = build_release_plan(CURRENT_VERSION, root=ROOT)
    assert plan["ok"], plan["problems"]
    assert plan["tag"] == CURRENT_VERSION
    assert plan["changelog_entry"] is True
    assert plan["versions"]["problems"] == []
    assert plan["versions"]["app_version"] == plan["versions"]["chart_app_version"]
    assert plan["versions"]["package_version"] == plan["versions"]["chart_version"]
    assert plan["commit"]


def test_release_plan_carries_rollback_point_and_commands():
    plan = build_release_plan(CURRENT_VERSION, root=ROOT)
    rollback = plan["rollback_point"]
    assert rollback["commit"] == plan["commit"]
    assert rollback["command"]

    commands = plan["commands"]
    assert commands["tag"].startswith("git tag -a v13.0.0")
    assert "ENV=staging" in commands["deploy_staging"]
    assert "CANARY=1" in commands["deploy_prod_canary"]


def test_release_plan_lists_environment_files():
    plan = build_release_plan(CURRENT_VERSION, root=ROOT)
    for env, relative in plan["environment_files"].items():
        assert (ROOT / relative).exists(), f"{env} overlay missing: {relative}"


def test_changelog_has_unreleased_and_current_version():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [Unreleased]" in text
    assert has_changelog_entry(ROOT, CURRENT_VERSION)
    assert "keepachangelog.com" in text


def test_cli_reports_ready_release():
    result = _run("--version", CURRENT_VERSION, "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["tag"] == CURRENT_VERSION


def test_cli_fails_for_version_without_changelog_entry():
    result = _run("--version", "v9.9.9")
    assert result.returncode == 1
    assert "CHANGELOG.md has no" in result.stderr


def test_execute_tag_command_keeps_message_as_one_argument():
    command = _git_tag_command("v13.0.0")

    assert command == [
        "git",
        "tag",
        "-a",
        "v13.0.0",
        "-m",
        "release v13.0.0",
    ]


# -- fake repository edge cases ---------------------------------------------


def test_missing_changelog_entry_can_be_bypassed(fake_repo):
    # keep the app version consistent with the fake release, drop the entry
    (fake_repo / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n", encoding="utf-8"
    )
    plan = build_release_plan("v13.0.0", root=fake_repo)
    assert plan["ok"] is False
    assert any("CHANGELOG" in problem for problem in plan["problems"])

    relaxed = build_release_plan(
        "v13.0.0", root=fake_repo, allow_missing_changelog=True
    )
    assert relaxed["ok"] is True


def test_invalid_version_is_rejected(fake_repo):
    plan = build_release_plan("13.0", root=fake_repo)
    assert plan["ok"] is False
    assert any("invalid release version" in problem for problem in plan["problems"])


def test_version_mismatch_is_reported(fake_repo):
    chart = fake_repo / "helm" / "vibe-trading" / "Chart.yaml"
    chart.write_text('version: 0.1.0\nappVersion: "12.0.0"\n', encoding="utf-8")
    consistency = version_consistency(fake_repo)
    assert any("app version mismatch" in problem for problem in consistency["problems"])

    plan = build_release_plan("v13.0.0", root=fake_repo)
    assert plan["ok"] is False


def test_missing_version_files_are_reported(fake_repo):
    (fake_repo / "quant" / "__init__.py").write_text("", encoding="utf-8")
    consistency = version_consistency(fake_repo)
    assert any(
        "__version__ not found" in problem for problem in consistency["problems"]
    )


# -- environment layering ----------------------------------------------------


@pytest.mark.parametrize(
    "env,replicas,profile",
    [("dev", 1, "development"), ("staging", 2, "staging"), ("prod", 3, "production")],
)
def test_overlays_layer_each_environment(env, replicas, profile):
    overlay = ROOT / "k8s" / "overlays" / env
    kustomization = yaml.safe_load((overlay / "kustomization.yaml").read_text("utf-8"))
    assert kustomization["resources"] == ["../.."]
    assert kustomization["replicas"] == [{"name": "vibe-trading", "count": replicas}]
    assert kustomization["commonLabels"]["environment"] in {env, "production"}

    patch = yaml.safe_load((overlay / "env-patch.yaml").read_text("utf-8"))
    env_vars = {
        entry["name"]: entry["value"]
        for entry in patch["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env_vars["VIBE_PROFILE"] == profile


def test_base_kustomizations_reference_existing_files():
    for directory in (ROOT / "k8s", ROOT / "k8s" / "base"):
        kustomization = yaml.safe_load(
            (directory / "kustomization.yaml").read_text(encoding="utf-8")
        )
        for resource in kustomization["resources"]:
            assert (directory / resource).exists(), (
                f"{directory.name}: {resource} missing"
            )


def test_makefile_exposes_release_targets():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "release-check:" in text
    assert "release-tag:" in text
    assert "scripts/release/prepare_release.py" in text
