"""Central, audited entry point for settings and secrets (plan 3.3).

Sensitive values must not be read with scattered ``os.environ`` calls — that
scatters the read sites, makes rotation/audit impossible, and leaks values into
logs. Everything goes through here instead.

Resolution order for secrets:

1. ``<NAME>_FILE`` — a path whose file contents are the value. This is the
   Docker / Kubernetes secret-mount convention (what Sealed Secrets projects),
   so the same code works for env vars and mounted secrets.
2. ``<NAME>`` environment variable.
3. the caller's ``default``.

Values are never logged; :func:`mask` returns a value-free hint for diagnostics.
"""
from __future__ import annotations

import os
from pathlib import Path

from quant.common.errors import ConfigurationError

_SECRET_MARKERS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE",
)


def is_secret_name(name: str) -> bool:
    """Heuristic: does this setting name hold a credential?"""
    upper = str(name).upper()
    return any(marker in upper for marker in _SECRET_MARKERS)


def _read_file(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def get_setting(name: str, *, default: str = "") -> str:
    """Plain (non-secret) setting from the environment."""
    return os.environ.get(name, default)


def get_secret(name: str, *, default: str = "") -> str:
    """Resolve a secret from ``<NAME>_FILE`` then ``<NAME>`` then ``default``."""
    from_file = _read_file(os.environ.get(f"{name}_FILE", ""))
    if from_file:
        return from_file
    return os.environ.get(name, default)


def require_secret(name: str) -> str:
    """Like :func:`get_secret` but raises when the secret is missing."""
    value = get_secret(name)
    if not value:
        raise ConfigurationError(
            f"缺少必需密钥 {name}（设置环境变量 {name} 或 {name}_FILE 指向密钥文件）"
        )
    return value


def secret_source(name: str) -> str:
    """Where a secret would come from — ``file`` / ``env`` / ``missing``."""
    if _read_file(os.environ.get(f"{name}_FILE", "")):
        return "file"
    if os.environ.get(name):
        return "env"
    return "missing"


def mask(value: str) -> str:
    """Value-free placeholder safe to log."""
    return "***" if not value else f"***({len(str(value))} chars)"


__all__ = [
    "is_secret_name",
    "get_setting",
    "get_secret",
    "require_secret",
    "secret_source",
    "mask",
]
