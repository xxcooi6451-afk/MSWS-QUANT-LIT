from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCKFILE = ROOT / "requirements-lock.txt"


def test_runtime_lockfile_is_version_controlled() -> None:
    """The runtime lockfile must be part of the repository, not a local artifact."""
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "requirements-lock.txt"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        "requirements-lock.txt is not tracked by Git; "
        "Docker and CI already depend on it, so it must be committed"
    )
    assert result.stdout.strip() == "requirements-lock.txt"
    assert LOCKFILE.is_file()
    assert LOCKFILE.stat().st_size > 0
