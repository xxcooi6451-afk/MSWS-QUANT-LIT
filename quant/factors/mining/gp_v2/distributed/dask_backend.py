"""Dask distributed evaluation backend."""

from __future__ import annotations

from typing import Any, Callable

try:
    import dask
    import dask.distributed

    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False
    dask = None
    distributed = None


class DaskBackend:
    """Dask-based distributed evaluation backend."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if not DASK_AVAILABLE:
            raise RuntimeError("Dask is not installed")
        self.config = config or {}
        self.client = None

    def initialize(self) -> bool:
        """Initialize Dask client."""
        try:
            if self.client is None:
                self.client = dask.distributed.Client(**self.config.get("client", {}))
        except Exception:
            return False
        return True

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Submit a function for distributed execution."""
        if self.client is None:
            self.initialize()
        if self.client is None:
            raise RuntimeError("Dask client not initialized")
        return self.client.submit(fn, *args, **kwargs)

    def map(self, fn: Callable[..., Any], items: list[Any], *args: Any, **kwargs: Any) -> list[Any]:
        """Map a function over items in parallel."""
        if self.client is None:
            self.initialize()
        if self.client is None:
            raise RuntimeError("Dask client not initialized")
        futures = [self.client.submit(fn, item, *args, **kwargs) for item in items]
        return self.client.gather(futures)

    def shutdown(self) -> None:
        """Shutdown Dask client."""
        if self.client:
            self.client.close()
            self.client = None
