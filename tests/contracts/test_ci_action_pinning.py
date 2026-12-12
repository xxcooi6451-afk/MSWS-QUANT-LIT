"""Supply-chain contract: third-party GitHub Actions must be SHA-pinned."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
USES_RE = re.compile(r"^\s*uses:\s*(?P<ref>\S+)", re.MULTILINE)
SHA_RE = re.compile(r"@[0-9a-f]{40}$")


def _uses_refs() -> list[str]:
    refs: list[str] = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        refs.extend(
            match.strip()
            for match in USES_RE.findall(path.read_text(encoding="utf-8"))
        )
    return refs


def test_all_workflow_actions_are_sha_pinned():
    refs = _uses_refs()
    assert refs, "workflow action references were not found"
    unpinned = [ref for ref in refs if not SHA_RE.search(ref)]
    assert not unpinned, f"unpinned GitHub Actions: {unpinned}"


def test_local_and_third_party_actions_are_distinct():
    refs = _uses_refs()
    assert all("/" in ref for ref in refs), refs
    assert any(
        ref.startswith("google/osv-scanner-action/osv-scanner-action@")
        for ref in refs
    )


def test_slsa_subject_is_image_digest():
    deploy = (WORKFLOWS / "deploy.yml").read_text(encoding="utf-8")
    assert "base64_subject=" in deploy
    assert 'base64-subject: "${{ github.sha }}"' not in deploy
    assert "base64-subject: ${{ needs.build-and-deploy.outputs.base64_subject }}" in deploy
