"""Distributed evaluation backends (Ray, Dask, GPU) - optional dependencies."""

from __future__ import annotations

try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    ray = None

try:
    import dask
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False
    dask = None

try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
except ImportError:
    GPU_AVAILABLE = False

__all__ = [
    "RAY_AVAILABLE",
    "DASK_AVAILABLE",
    "GPU_AVAILABLE",
    "create_ray_backend",
    "create_dask_backend",
    "create_gpu_evaluator",
]


from typing import Any


def create_ray_backend(config: dict[str, Any] | None = None) -> Any:
    """Create a Ray distributed evaluation backend."""
    if not RAY_AVAILABLE:
        raise RuntimeError("Ray is not installed")
    from .ray_backend import RayBackend
    return RayBackend(config)


def create_dask_backend(config: dict[str, Any] | None = None) -> Any:
    """Create a Dask distributed evaluation backend."""
    if not DASK_AVAILABLE:
        raise RuntimeError("Dask is not installed")
    from .dask_backend import DaskBackend
    return DaskBackend(config)


def create_gpu_evaluator(config: dict[str, Any] | None = None) -> Any:
    """Create a GPU-accelerated evaluator."""
    if not GPU_AVAILABLE:
        raise RuntimeError("GPU/CUDA not available")
    from .gpu_eval import GPUEvaluator
    return GPUEvaluator(config)
