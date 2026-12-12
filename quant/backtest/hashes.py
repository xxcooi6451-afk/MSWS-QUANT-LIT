"""S3: 回测三 hash（parameter/config/environment）权威实现。

算法与既有 parameter_hash 惯例一致（sha256 + canonical json），
本模块是唯一权威实现；旧调用点收敛留待单独 refactor。
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

_CONFIG_KEYS = (
    "symbol", "code", "start", "end", "strategy_type", "type", "params",
    "cash", "fee", "fee_rate", "slippage", "slippage_rate",
    "engine_version", "execution_timing",
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _sha(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def parameter_hash(params: dict[str, Any]) -> str:
    return _sha(params or {})


def config_hash(config: dict[str, Any]) -> str:
    norm = {k: (parameter_hash(config.get("params") or {}) if k == "params"
                else config.get(k))
            for k in _CONFIG_KEYS if k in config}
    return _sha(norm)


def environment_hash() -> str:
    packages: dict[str, str] = {}
    for name in ("numpy", "pandas", "scipy", "duckdb", "openai",
                 "lightgbm", "xgboost", "pyarrow"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "missing"
    return _sha({"python": platform.python_version(),
                 "platform": platform.platform(),
                 "packages": packages})


def code_commit(cwd: str | Path | None = None) -> str:
    """Return the current Git commit, or UNKNOWN when unavailable."""
    root = Path(cwd) if cwd is not None else Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN"
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else "UNKNOWN"


def bars_sha256(bars: Any) -> str:
    """Canonical content hash for OHLCV bars (single authoritative form)."""
    rows = [
        [
            str(bar["date"]),
            float(bar["open"]),
            float(bar["high"]),
            float(bar["low"]),
            float(bar["close"]),
            float(bar["volume"]),
        ]
        for bar in bars
    ]
    blob = json.dumps(rows, allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()
