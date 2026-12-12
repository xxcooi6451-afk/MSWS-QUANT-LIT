"""Persistent factor-panel cache for the unified evaluator (plan 1.3).

A repeated scan (e.g. re-running a search over a frozen snapshot) recomputes the
same ``expression -> DataFrame`` panels every process start. This cache keys on
``(panel fingerprint, expression)`` so a fresh process can reload the panel from
disk instead of re-evaluating the expression tree.

The fingerprint covers every frame's shape, columns, index and values, so
changing the data is always a cache miss — a hit means the exact same input.
Layout: ``<root>/<fingerprint>/<sha256(expression)>.pkl``.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

_FINGERPRINT_VERSION = "v1"


def panel_fingerprint(panel: Mapping[str, pd.DataFrame]) -> str:
    """Deterministic fingerprint of a ``{feature: DataFrame}`` panel."""
    hasher = hashlib.sha256()
    hasher.update(_FINGERPRINT_VERSION.encode())
    for name in sorted(panel):
        frame = panel[name]
        hasher.update(str(name).encode())
        hasher.update(str(frame.shape).encode())
        hasher.update(",".join(str(col) for col in frame.columns).encode())
        # hash_pandas_object covers dtype-aware values *and* the index.
        hashed = pd.util.hash_pandas_object(frame, index=True)
        hasher.update(hashed.to_numpy().tobytes())
    return hasher.hexdigest()[:32]


class FactorPanelCache:
    """Disk + in-memory cache of evaluated factor panels."""

    def __init__(
        self,
        root: str | Path,
        fingerprint: str,
        *,
        enabled: bool = True,
    ) -> None:
        self.directory = Path(root) / fingerprint
        self.enabled = bool(enabled)
        self._memory: dict[str, pd.DataFrame] = {}
        self.hits = 0
        self.misses = 0
        self.writes = 0

    @staticmethod
    def _key(expression: str) -> str:
        return hashlib.sha256(expression.encode("utf-8")).hexdigest()[:32]

    def _path(self, expression: str) -> Path:
        return self.directory / f"{self._key(expression)}.pkl"

    def get(self, expression: str) -> pd.DataFrame | None:
        """Return the cached panel for ``expression`` or ``None`` on a miss."""
        if not self.enabled:
            return None
        if expression in self._memory:
            self.hits += 1
            return self._memory[expression]
        path = self._path(expression)
        if not path.exists():
            self.misses += 1
            return None
        try:
            with path.open("rb") as handle:
                value = pickle.load(handle)
        except Exception as exc:  # corrupt/partial cache file -> recompute
            log.warning("[panel_cache] 缓存不可用 %s: %s", path, exc)
            self.misses += 1
            return None
        self._memory[expression] = value
        self.hits += 1
        return value

    def set(self, expression: str, value: pd.DataFrame) -> None:
        """Store ``value`` for ``expression`` (best effort, never raises)."""
        if not self.enabled:
            return
        self._memory[expression] = value
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self._path(expression)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)  # atomic-ish: readers never see a half-written file
            self.writes += 1
        except Exception as exc:  # cache must never break evaluation
            log.warning("[panel_cache] 写盘失败 %s: %s", expression, exc)

    def clear(self) -> None:
        """Drop in-memory entries *and* the on-disk files for this fingerprint."""
        self._memory.clear()
        if self.directory.exists():
            for path in self.directory.glob("*.pkl"):
                with contextlib.suppress(OSError):
                    path.unlink()

    def clear_memory(self) -> None:
        """Drop only the in-memory layer (keeps the shared disk cache intact)."""
        self._memory.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "directory": str(self.directory),
            "memory_entries": len(self._memory),
            "disk_entries": (
                len(list(self.directory.glob("*.pkl")))
                if self.directory.exists()
                else 0
            ),
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
        }


__all__ = ["panel_fingerprint", "FactorPanelCache"]
