"""Ray distributed evaluation backend."""

from __future__ import annotations

from typing import Any, Callable

try:
    import ray

    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    ray = None


class _Future:
    """Fake future for when ray is not available."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def value(self) -> Any:
        return self._value


class RayBackend:
    """Ray-based distributed evaluation backend."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if not RAY_AVAILABLE:
            raise RuntimeError("Ray is not installed")
        self.config = config or {}
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize Ray cluster connection."""
        try:
            if RAY_AVAILABLE and ray is not None and not ray.is_initialized():
                ray.init(ignore_reinit_error=True, **self.config.get("ray_init", {}))
        except Exception:
            return False
        self._initialized = True
        return True

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Submit a function for distributed execution."""
        if not self._initialized:
            self.initialize()
        if RAY_AVAILABLE and ray is not None and ray.is_initialized():
            remote_fn = ray.remote(fn)
            return remote_fn.remote(*args, **kwargs)
        # Fallback for testing without ray
        return _Future(fn(*args, **kwargs))

    def map(self, fn: Callable[..., Any], items: list[Any], *args: Any, **kwargs: Any) -> list[Any]:
        """Map a function over items in parallel."""
        if not self._initialized:
            self.initialize()
        if RAY_AVAILABLE and ray is not None and ray.is_initialized():
            remote_fn = ray.remote(fn)
            futures = [remote_fn.remote(item, *args, **kwargs) for item in items]
            return ray.get(futures)  # type: ignore[no-any-return]
        # Fallback for testing without ray
        return [fn(item, *args, **kwargs) for item in items]

    def shutdown(self) -> None:
        """Shutdown Ray connection."""
        if RAY_AVAILABLE and ray is not None and ray.is_initialized():
            ray.shutdown()
        self._initialized = False


def create_ray_backend(config: dict[str, Any] | None = None) -> RayBackend:
    """Create a Ray backend instance."""
    return RayBackend(config)
