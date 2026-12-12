"""Distributed Factor Evaluation (Ray/Dask) - 与原文件一致的实现。"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, TYPE_CHECKING

import pandas as pd

from quant.factors.mining.diagnostics import (
    evaluate_factor_diagnostics,
)
from quant.factors.mining.operators import OperatorSpec
from quant.services.factor_mining import (
    _preprocess_factor_panel,
)

if TYPE_CHECKING:
    import ray  # type: ignore[import-not-found]
    from dask.distributed import Client as DaskClient  # type: ignore[import-not-found]
    import dask  # type: ignore[import-not-found]

# 尝试导入 Ray
try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    ray = None

# 尝试导入 Dask
try:
    import dask
    from dask.distributed import Client as DaskClient, as_completed
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False
    dask = None
    DaskClient = None
    as_completed = None

# 尝试导入 Optuna
try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    optuna = None


class DistributedFactorEvaluator:
    """Distributed factor evaluation using Ray or Dask.

    与原文件一致：内联初始化，不使用单独的后端类。
    """

    def __init__(
        self,
        backend: str = "ray",  # "ray" or "dask"
        n_workers: int | None = None,
        address: str | None = None,
    ):
        self.backend = backend
        self.n_workers = n_workers
        self.address = address
        self._client: Any = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize distributed backend."""
        if self._initialized:
            return

        if self.backend == "ray":
            if not RAY_AVAILABLE:
                raise RuntimeError("Ray not installed. Install with: pip install ray")
            assert ray is not None
            ray.init(address=self.address, num_cpus=self.n_workers, ignore_reinit_error=True)
            self._initialized = True

        elif self.backend == "dask":
            if not DASK_AVAILABLE:
                raise RuntimeError("Dask not installed. Install with: pip install dask distributed")
            assert DaskClient is not None
            self._client = DaskClient(
                address=self.address,
                n_workers=self.n_workers,
                threads_per_worker=1,
                processes=True,
            )
            self._initialized = True

        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def shutdown(self) -> None:
        """Shutdown distributed backend."""
        if self.backend == "ray" and RAY_AVAILABLE:
            assert ray is not None
            ray.shutdown()
        elif self.backend == "dask" and self._client:
            self._client.close()
        self._initialized = False

    @staticmethod
    def _evaluate_operator_remote(
        operator_spec: dict[str, Any],
        panel_data: dict[str, Any],
        forward_returns_data: dict[str, Any],
        preprocessing: str,
        validation_ratio: float,
    ) -> dict[str, Any]:
        """Remote evaluation function (must be at module level for serialization)."""
        # Reconstruct objects
        operator = OperatorSpec(**operator_spec)
        panel = {k: pd.DataFrame(v) for k, v in panel_data.items()}
        forward_returns = pd.DataFrame(forward_returns_data)

        close = panel["close"]
        volume = panel.get("volume")
        factor = operator.apply(close, volume)
        factor = _preprocess_factor_panel(factor, preprocessing)

        diagnostics = evaluate_factor_diagnostics(
            factor, forward_returns, validation_ratio=validation_ratio
        )
        return {
            "operator_name": operator.name,
            "composite_score": diagnostics.composite_score,
            "validation_icir": diagnostics.validation_icir,
            "validation_status": diagnostics.validation_status,
            "diagnostics": diagnostics.to_dict(),
        }

    def evaluate_operators(
        self,
        operators: list[OperatorSpec],
        panel: dict[str, pd.DataFrame],
        forward_returns: pd.DataFrame,
        preprocessing: str = "winsorize+standardize",
        validation_ratio: float = 0.2,
    ) -> list[dict[str, Any]]:
        """Evaluate multiple operators in parallel."""
        if not self._initialized:
            self.initialize()

        # Serialize data for remote execution
        panel_data: dict[str, Any] = {k: v.to_dict() for k, v in panel.items()}
        forward_returns_data: dict[str, Any] = forward_returns.to_dict()
        operator_specs: list[dict[str, Any]] = [asdict(op) for op in operators]

        results: list[dict[str, Any]] = []

        if self.backend == "ray":
            if not RAY_AVAILABLE:
                raise RuntimeError("Ray not available")
            assert ray is not None
            # Use a typed remote function to avoid untyped-decorator error
            remote_eval = ray.remote(self._evaluate_operator_remote)

            futures = [
                remote_eval.remote(op_spec, panel_data, forward_returns_data, preprocessing, validation_ratio)
                for op_spec in operator_specs
            ]
            results = list(ray.get(futures))

        elif self.backend == "dask":
            if not DASK_AVAILABLE:
                raise RuntimeError("Dask not available")
            assert self._client is not None
            assert as_completed is not None
            futures = [
                self._client.submit(
                    self._evaluate_operator_remote,
                    op_spec, panel_data, forward_returns_data, preprocessing, validation_ratio
                )
                for op_spec in operator_specs
            ]
            for f in as_completed(futures):
                result: Any = f.result()
                results.append(result)

        else:
            results = [
                self._evaluate_operator_remote(op_spec, panel_data, forward_returns_data, preprocessing, validation_ratio)
                for op_spec in operator_specs
            ]

        return results


__all__ = [
    "DistributedFactorEvaluator",
    "RAY_AVAILABLE",
    "DASK_AVAILABLE",
    "OPTUNA_AVAILABLE",
]
