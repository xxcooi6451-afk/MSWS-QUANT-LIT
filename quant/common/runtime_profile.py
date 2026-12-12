"""Machine-adaptive runtime profile.

One place that answers "how many workers / how much memory / which threads"
for the machine we are actually running on, so the parallel call sites stop
guessing.

Design notes (tuned for many-core CPU boxes without a usable GPU):

* **Processes, not threads, for CPU-bound work.** Factor evaluation is pure
  Python + numpy; a thread pool loses to the GIL (measured 0.63x at n_jobs=4).
* **Cap BLAS threads inside workers.** ``W workers x B BLAS threads`` oversub-
  scribes the box; pinning BLAS to 1 per worker and letting the process pool
  supply the parallelism is the usual win.
* **Reserve headroom.** Leave a slice of the cores for the OS, IO and the
  parent process instead of saturating every logical core.

Every knob is overridable by environment so a different box (or CI) can tune
without touching code:

    VIBE_WORKERS          fixed worker count (wins over the heuristic)
    VIBE_RESERVED_CORES   cores to leave free
    VIBE_BLAS_THREADS     BLAS threads per worker (default 1)
    VIBE_MEMORY_BUDGET_GB memory budget for batch jobs
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "RuntimeProfile",
    "runtime_profile",
    "worker_count",
    "blas_threads",
    "apply_thread_env",
    "describe_runtime",
]

# Conservative interactive defaults. Batch / overnight runs can explicitly
# override both through VIBE_WORKERS and VIBE_MEMORY_BUDGET_GB.
_INTERACTIVE_WORKER_CAP = 6
_INTERACTIVE_MEMORY_CAP_GB = 16.0


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


def _total_memory_bytes() -> int | None:
    """Total physical memory, or None when it cannot be detected."""
    try:  # psutil is optional
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    # Windows fallback: no stdlib API, so report unknown rather than guess.
    return None


@dataclass(frozen=True)
class RuntimeProfile:
    """Resolved concurrency and memory budget for this machine."""

    logical_cores: int
    reserved_cores: int
    workers: int
    blas_threads: int
    total_memory_gb: float | None
    memory_budget_gb: float | None

    @property
    def is_cpu_bound_parallel(self) -> bool:
        return self.workers >= 2

    def as_dict(self) -> dict[str, object]:
        return {
            "logical_cores": self.logical_cores,
            "reserved_cores": self.reserved_cores,
            "workers": self.workers,
            "blas_threads": self.blas_threads,
            "total_memory_gb": self.total_memory_gb,
            "memory_budget_gb": self.memory_budget_gb,
        }


def _resolve() -> RuntimeProfile:
    cores = max(1, os.cpu_count() or 1)

    reserved = _env_int("VIBE_RESERVED_CORES")
    if reserved is None:
        # Leave ~20% (at least 2 cores) for the OS / IO / parent process.
        reserved = max(2, cores // 5)
    reserved = max(0, min(reserved, cores - 1)) if cores > 1 else 0

    workers = _env_int("VIBE_WORKERS")
    if workers is None:
        workers = min(cores - reserved, _INTERACTIVE_WORKER_CAP)
    workers = max(1, min(workers, cores))

    blas = _env_int("VIBE_BLAS_THREADS")
    if blas is None:
        blas = 1
    blas = max(1, blas)

    total_bytes = _total_memory_bytes()
    total_gb = round(total_bytes / 1024**3, 1) if total_bytes else None

    budget = _env_float("VIBE_MEMORY_BUDGET_GB")
    if budget is None and total_gb is not None:
        # Keep both OS headroom and an interactive ceiling. Explicit batch
        # budgets remain available for overnight, exclusive-machine runs.
        budget = round(min(total_gb * 0.7, _INTERACTIVE_MEMORY_CAP_GB), 1)

    return RuntimeProfile(
        logical_cores=cores,
        reserved_cores=reserved,
        workers=workers,
        blas_threads=blas,
        total_memory_gb=total_gb,
        memory_budget_gb=budget,
    )


@lru_cache(maxsize=1)
def runtime_profile() -> RuntimeProfile:
    """Cached profile for the current process."""
    return _resolve()


def worker_count(requested: int | None = None) -> int:
    """Worker count for a parallel section.

    ``requested`` is honoured when it is a positive number smaller than the
    machine budget; ``-1``/``0``/``None`` mean "use the whole budget".
    """
    budget = runtime_profile().workers
    if requested is None or requested <= 0:
        return budget
    return max(1, min(int(requested), budget))


def blas_threads() -> int:
    """BLAS threads to use inside a worker process."""
    return runtime_profile().blas_threads


def apply_thread_env(force: bool = False) -> dict[str, str]:
    """Pin BLAS/OMP thread counts for worker processes.

    Must run before numpy is imported to take effect, so it is wired into
    ``conftest`` and into process-pool initializers rather than being called
    deep inside a computation. Existing values are respected unless
    ``force`` is set.
    """
    value = str(blas_threads())
    applied: dict[str, str] = {}
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        current = os.environ.get(name)
        if current and not force:
            applied[name] = current
            continue
        os.environ[name] = value
        applied[name] = value
    return applied


def describe_runtime() -> str:
    p = runtime_profile()
    mem = f"{p.total_memory_gb} GB" if p.total_memory_gb else "unknown"
    budget = f"{p.memory_budget_gb} GB" if p.memory_budget_gb else "unknown"
    return (
        f"cores={p.logical_cores} reserved={p.reserved_cores} workers={p.workers} "
        f"blas_threads={p.blas_threads} ram={mem} budget={budget}"
    )
