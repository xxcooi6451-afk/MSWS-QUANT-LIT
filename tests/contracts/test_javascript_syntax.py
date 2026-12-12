"""Contract: every frontend JS file must be syntactically valid.

The sector.js loader-deletion bug (2026-10-16) shipped because no gate
validated JavaScript parseability.  This test blocks that class of defect
before it reaches the working tree.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
JS_DIR = ROOT / "deploy" / "frontend" / "js"


def _js_files() -> list[Path]:
    return sorted(JS_DIR.glob("*.js"))


def test_frontend_js_directory_has_files():
    files = _js_files()
    assert len(files) >= 10, f"expected at least 10 JS files, found {len(files)}"


def test_every_frontend_js_file_is_syntactically_valid():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    files = _js_files()
    assert files, "no JS files found"

    for path in files:
        script = (
            "try { new Function("
            f"require('fs').readFileSync({str(path)!r}, 'utf8')"
            "); } catch(e) { console.error(e.message); process.exit(1); }"
        )
        result = subprocess.run(
            [node, "-e", script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0, (
            f"{path.name} has a JavaScript syntax error:\n"
            f"{result.stderr or result.stdout}"
        )
