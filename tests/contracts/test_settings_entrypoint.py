"""Plan 3.3: secrets go through ``quant.common.settings``, not scattered env reads.

`get_secret` also honours the ``<NAME>_FILE`` convention, which is how Docker /
Kubernetes (Sealed Secrets) mount credentials — so the same code path serves
env vars and mounted secret files.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from quant.common.errors import ConfigurationError
from quant.common.settings import (
    get_secret,
    get_setting,
    is_secret_name,
    mask,
    require_secret,
    secret_source,
)

ROOT = Path(__file__).resolve().parents[2]
QUANT = ROOT / "quant"
SETTINGS_MODULE = QUANT / "common" / "settings.py"
SCAN_ROOTS = (QUANT, ROOT / "deploy")

# Reviewed exceptions: (relative path, env var) -> reason. Keep this empty if
# possible; entries here must be deleted once the file routes through settings.
KNOWN_DIRECT_SECRET_READS: dict[tuple[str, str], str] = {}


# -- behaviour ---------------------------------------------------------------


def test_secret_prefers_file_over_env(tmp_path, monkeypatch):
    secret_file = tmp_path / "token"
    secret_file.write_text("from-file\n", encoding="utf-8")
    monkeypatch.setenv("VIBE_TEST_TOKEN_FILE", str(secret_file))
    monkeypatch.setenv("VIBE_TEST_TOKEN", "from-env")

    assert get_secret("VIBE_TEST_TOKEN") == "from-file"
    assert secret_source("VIBE_TEST_TOKEN") == "file"


def test_secret_falls_back_to_env_then_default(monkeypatch):
    monkeypatch.delenv("VIBE_TEST_TOKEN", raising=False)
    monkeypatch.delenv("VIBE_TEST_TOKEN_FILE", raising=False)
    assert get_secret("VIBE_TEST_TOKEN", default="fallback") == "fallback"
    assert secret_source("VIBE_TEST_TOKEN") == "missing"

    monkeypatch.setenv("VIBE_TEST_TOKEN", "from-env")
    assert get_secret("VIBE_TEST_TOKEN") == "from-env"
    assert secret_source("VIBE_TEST_TOKEN") == "env"


def test_missing_secret_file_path_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_TEST_TOKEN_FILE", str(tmp_path / "nope"))
    monkeypatch.setenv("VIBE_TEST_TOKEN", "from-env")
    assert get_secret("VIBE_TEST_TOKEN") == "from-env"


def test_require_secret_raises_when_missing(monkeypatch):
    monkeypatch.delenv("VIBE_TEST_TOKEN", raising=False)
    monkeypatch.delenv("VIBE_TEST_TOKEN_FILE", raising=False)
    with pytest.raises(ConfigurationError):
        require_secret("VIBE_TEST_TOKEN")

    monkeypatch.setenv("VIBE_TEST_TOKEN", "x")
    assert require_secret("VIBE_TEST_TOKEN") == "x"


def test_mask_never_leaks_the_value():
    assert mask("") == "***"
    masked = mask("sk-super-secret-1234")
    assert "secret" not in masked
    assert "1234" not in masked


def test_get_setting_reads_plain_env(monkeypatch):
    monkeypatch.setenv("VIBE_TEST_DIR", "./x")
    assert get_setting("VIBE_TEST_DIR") == "./x"
    assert get_setting("VIBE_TEST_ABSENT", default="d") == "d"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("OPENAI_API_KEY", True),
        ("TUSHARE_TOKEN", True),
        ("DB_PASSWORD", True),
        ("RDS_API_KEY", True),
        ("VIBE_FLAGS_FILE", False),
        ("QUANT_FACTOR_ROOT", False),
        ("GIT_COMMIT", False),
    ],
)
def test_is_secret_name_heuristic(name, expected):
    assert is_secret_name(name) is expected


# -- repo scan ---------------------------------------------------------------


def _env_literal_keys(node: ast.AST) -> list[str]:
    """Literal env var names read by this node, if it is an env read."""
    if isinstance(node, ast.Subscript):
        target = node.value
        if isinstance(target, ast.Attribute) and target.attr == "environ":
            index = node.slice
            if isinstance(index, ast.Constant) and isinstance(index.value, str):
                return [index.value]
        return []
    if isinstance(node, ast.Call):
        func = node.func
        is_environ_get = (
            isinstance(func, ast.Attribute)
            and func.attr == "get"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "environ"
        )
        is_getenv = (
            isinstance(func, ast.Attribute)
            and func.attr == "getenv"
            and isinstance(func.value, ast.Name)
            and func.value.id == "os"
        )
        if (is_environ_get or is_getenv) and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                return [first.value]
    return []


def _scattered_secret_reads() -> dict[tuple[str, str], list[int]]:
    found: dict[tuple[str, str], list[int]] = {}
    for root in SCAN_ROOTS:
        for path in root.rglob("*.py"):
            if path == SETTINGS_MODULE or path.name.startswith("_"):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                for name in _env_literal_keys(node):
                    if is_secret_name(name):
                        key = (path.relative_to(ROOT).as_posix(), name)
                        found.setdefault(key, []).append(node.lineno)
    return found


def test_no_scattered_secret_env_reads():
    unexpected = {
        key: lines
        for key, lines in _scattered_secret_reads().items()
        if key not in KNOWN_DIRECT_SECRET_READS
    }
    assert not unexpected, (
        "route these through quant.common.settings.get_secret (or add a reviewed "
        f"KNOWN_DIRECT_SECRET_READS entry): {unexpected}"
    )


def test_direct_secret_read_allowlist_is_not_stale():
    actual = set(_scattered_secret_reads())
    stale = sorted(set(KNOWN_DIRECT_SECRET_READS) - actual)
    assert not stale, f"these reads no longer exist, delete them: {stale}"
