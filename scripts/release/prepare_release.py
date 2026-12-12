#!/usr/bin/env python3
"""Prepare a release: verify CHANGELOG + version consistency, emit a plan.

Plan 7.2 requires every release to be locatable and rollback-able:

* the release version must already have a CHANGELOG entry;
* app versions (``quant.__version__`` ↔ Helm ``appVersion``) and package
  versions (``pyproject.toml`` ↔ Helm ``version``) must agree;
* the plan records the commit, the previous tag (rollback point) and the exact
  commands to tag / deploy.

Default is a **dry run**; pass ``--execute`` to actually create the git tag.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def changelog_entry_version(version: str) -> str:
    """Normalise ``v1.2.3`` / ``1.2.3`` so both spellings match."""
    return version.strip().lstrip("vV")


def has_changelog_entry(root: Path, version: str) -> bool:
    text = _read_text(root / "CHANGELOG.md")
    wanted = changelog_entry_version(version)
    return bool(
        re.search(rf"^##\s*\[v?{re.escape(wanted)}\]", text, flags=re.MULTILINE)
    )


def package_version(root: Path) -> str | None:
    try:
        with (root / "pyproject.toml").open("rb") as handle:
            payload = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    version = payload.get("project", {}).get("version")
    return str(version) if version else None


def app_version(root: Path) -> str | None:
    text = _read_text(root / "quant" / "__init__.py")
    match = re.search(
        r'^__version__\s*=\s*["\']([^"\']+)["\']', text, flags=re.MULTILINE
    )
    return match.group(1) if match else None


def chart_versions(root: Path) -> tuple[str | None, str | None]:
    text = _read_text(root / "helm" / "vibe-trading" / "Chart.yaml")
    version = re.search(r"^version:\s*(\S+)", text, flags=re.MULTILINE)
    app = re.search(r"^appVersion:\s*[\"']?(\S+?)[\"']?\s*$", text, flags=re.MULTILINE)
    return (
        version.group(1) if version else None,
        app.group(1) if app else None,
    )


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    value = result.stdout.strip()
    return value or None


def version_consistency(
    root: Path,
    *,
    expected_app_version: str | None = None,
) -> dict:
    """Check app/package version alignment; ``expected`` only applies to app."""
    pkg = package_version(root)
    app = app_version(root)
    chart_version, chart_app = chart_versions(root)

    problems: list[str] = []
    if pkg is None:
        problems.append("pyproject.toml: project.version not found")
    elif chart_version is None:
        problems.append("helm/vibe-trading/Chart.yaml: version not found")
    elif pkg != chart_version:
        problems.append(
            f"package version mismatch: pyproject={pkg} chart={chart_version}"
        )

    if app is None:
        problems.append("quant/__init__.py: __version__ not found")
    elif chart_app is None:
        problems.append("helm/vibe-trading/Chart.yaml: appVersion not found")
    elif app != chart_app:
        problems.append(f"app version mismatch: quant={app} chart={chart_app}")
    elif expected_app_version and app != changelog_entry_version(expected_app_version):
        problems.append(
            f"app version does not match the release: quant={app} "
            f"release={changelog_entry_version(expected_app_version)}"
        )

    return {
        "package_version": pkg,
        "app_version": app,
        "chart_version": chart_version,
        "chart_app_version": chart_app,
        "problems": problems,
    }


def build_release_plan(
    version: str,
    *,
    root: Path,
    allow_missing_changelog: bool = False,
) -> dict:
    """Collect everything needed to tag and deploy a release."""
    problems: list[str] = []
    if not version or not re.fullmatch(r"v?\d+\.\d+\.\d+", version.strip()):
        problems.append(f"invalid release version: {version!r} (expected vX.Y.Z)")

    changelog_ok = has_changelog_entry(root, version) if version else False
    if version and not changelog_ok and not allow_missing_changelog:
        problems.append(
            f"CHANGELOG.md has no '## [{changelog_entry_version(version)}]' entry"
        )

    consistency = version_consistency(root, expected_app_version=version)
    problems.extend(consistency["problems"])

    commit = _git(root, "rev-parse", "--short", "HEAD")
    previous_tag = _git(root, "describe", "--tags", "--abbrev=0")
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")

    tag = version.strip() if version else ""
    if tag and not tag.startswith("v"):
        tag = f"v{tag}"

    return {
        "version": changelog_entry_version(version) if version else "",
        "tag": tag,
        "image_tag": changelog_entry_version(version) if version else "",
        "commit": commit,
        "branch": branch,
        "rollback_point": {
            "previous_tag": previous_tag,
            "commit": commit,
            "command": (
                f"helm rollback vibe-trading --namespace vibe-trading  # or deploy "
                f"{previous_tag}"
                if previous_tag
                else "first release: no previous tag to roll back to"
            ),
        },
        "changelog_entry": changelog_ok,
        "versions": consistency,
        "environment_files": {
            env: str(path.relative_to(root))
            for env, path in (
                ("dev", root / "k8s" / "overlays" / "dev" / "kustomization.yaml"),
                (
                    "staging",
                    root / "k8s" / "overlays" / "staging" / "kustomization.yaml",
                ),
                ("prod", root / "k8s" / "overlays" / "prod" / "kustomization.yaml"),
            )
        },
        "commands": {
            "tag": f"git tag -a {tag} -m 'release {tag}'",
            "deploy_staging": (f"make deploy ENV=staging IMAGE=vibe-trading:{tag}"),
            "deploy_prod_canary": (
                f"make deploy ENV=production CANARY=1 IMAGE=vibe-trading:{tag}"
            ),
        },
        "ok": not problems,
        "problems": problems,
    }


def _git_tag_command(tag: str) -> list[str]:
    return ["git", "tag", "-a", tag, "-m", f"release {tag}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a release")
    parser.add_argument("--version", required=True, help="release version, e.g. v1.2.0")
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parents[2]),
        help="repository root (defaults to this checkout)",
    )
    parser.add_argument("--allow-missing-changelog", action="store_true")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--tag", action="store_true", help="create the git tag")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="actually run the tag command (default: dry run)",
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    plan = build_release_plan(
        args.version,
        root=root,
        allow_missing_changelog=args.allow_missing_changelog,
    )

    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        print(f"[release] version={plan['version']} tag={plan['tag']}")
        print(f"[release] branch={plan['branch']} commit={plan['commit']}")
        print(f"[release] rollback point: {plan['rollback_point']['previous_tag']}")
        print(f"[release] changelog entry: {plan['changelog_entry']}")
        for name, path in plan["environment_files"].items():
            print(f"[release] env {name}: {path}")
        for command in plan["commands"].values():
            print(f"[release]   {command}")
        for problem in plan["problems"]:
            print(f"[release] PROBLEM: {problem}", file=sys.stderr)

    if not plan["ok"]:
        return 1

    if args.tag:
        if not args.execute:
            print("[release] dry run; add --execute to create the tag")
            return 0
        command = _git_tag_command(plan["tag"])
        result = subprocess.run(command, cwd=str(root), check=False)
        return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
