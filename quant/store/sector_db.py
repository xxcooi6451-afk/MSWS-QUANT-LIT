"""Sector radar database access layer.

Provides safe, cached access to the concept database (stock table)
used by sector_radar.py for name→code lookups.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

# Thread-local cache for name→code map
_NAME_CODE_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


def _concept_db_path() -> Path | None:
    """Locate 通达信概念库（stock 名→代码）。

    优先级：
    1. VIBE_TDX_CONCEPT_DB / VIBE_CONCEPT_DB_PATH
    2. home/data/tdx_concept.db
    3. data/tdx_concept.db（仓库根）
    4. 旧路径 home|deploy/data/sectors/concept.db
    """
    root = Path(__file__).resolve().parents[2]  # vibe-trading/
    env_keys = ("VIBE_TDX_CONCEPT_DB", "VIBE_CONCEPT_DB_PATH")
    candidates: list[Path] = []
    for key in env_keys:
        raw = os.environ.get(key, "").strip()
        if raw:
            candidates.append(Path(raw))
    candidates.extend(
        [
            root / "home" / "data" / "tdx_concept.db",
            root / "data" / "tdx_concept.db",
            root / "home" / "data" / "sectors" / "concept.db",
            root / "deploy" / "data" / "sectors" / "concept.db",
        ]
    )
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.is_file():
            return path
    return None


def _load_name_code_map() -> dict[str, str]:
    """通达信 stock 表：股票名 → 六位代码（进程内按 mtime 缓存）。"""
    global _NAME_CODE_CACHE

    path = _concept_db_path()
    if not path:
        return {}

    try:
        mtime = float(path.stat().st_mtime)
    except OSError:
        return {}

    with _CACHE_LOCK:
        if (
            _NAME_CODE_CACHE.get("path") == str(path)
            and float(_NAME_CODE_CACHE.get("mtime") or 0) == mtime
            and isinstance(_NAME_CODE_CACHE.get("map"), dict)
            and _NAME_CODE_CACHE.get("map")
        ):
            cached = _NAME_CODE_CACHE["map"]
            if isinstance(cached, dict):
                return cached

    out: dict[str, str] = {}
    try:
        con = sqlite3.connect(path)
        try:
            for code, name in con.execute("SELECT code, name FROM stock"):
                nm = str(name or "").strip()
                # Simple 6-digit code normalization
                digits = "".join(ch for ch in str(code or "") if ch.isdigit())[-6:]
                if nm and digits and nm not in out:
                    out[nm] = digits
        finally:
            con.close()
    except Exception:
        return {}

    with _CACHE_LOCK:
        _NAME_CODE_CACHE["path"] = str(path)
        _NAME_CODE_CACHE["mtime"] = mtime
        _NAME_CODE_CACHE["map"] = out

    return out


def _resolve_lead_code(lead_stock: str) -> str:
    """领涨股汉字名 → 六位代码；已是代码则原样返回。"""
    raw = str(lead_stock or "").strip()
    if not raw:
        return ""
    # Quick check if already a 6-digit code
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) >= 6:
        return digits[-6:]
    if digits and len(digits) >= 6:
        return digits[-6:]
    return str(_load_name_code_map().get(raw, ""))


# Export for backward compatibility
def load_name_code_map() -> dict[str, str]:
    """Public API for loading name→code map."""
    return _load_name_code_map()


def resolve_lead_code(lead_stock: str) -> str:
    """Public API for resolving lead stock code."""
    return _resolve_lead_code(lead_stock)


__all__ = [
    "load_name_code_map",
    "resolve_lead_code",
]
