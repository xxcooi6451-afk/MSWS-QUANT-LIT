"""Thin compatibility facade for the BacktestService layers and runners."""
from __future__ import annotations

from collections.abc import Mapping
from threading import Lock
from typing import TYPE_CHECKING, Any, Final

from quant.services import backtest_service_compat as _compat
from quant.services import backtest_service_config as _config
from quant.services.backtest_service_runners import default_runners
from quant.services.backtest_service_runtime import _core
from quant.services.backtest_service_runtime_view import RuntimeView
from quant.services.backtest_service_runtime_names import log_event as log_event
from quant.services.backtest_service_storage import build_run_store

# Import mixins for runtime
from quant.services.backtest_service_attribution import BacktestAttributionMixin
from quant.services.backtest_service_execution import BacktestExecutionMixin
from quant.services.backtest_service_storage import BacktestStorageMixin

if TYPE_CHECKING:
    from quant.services.backtest_service_attribution import BacktestAttributionMixin as _BacktestAttributionMixin
    from quant.services.backtest_service_execution import BacktestExecutionMixin as _BacktestExecutionMixin
    from quant.services.backtest_service_storage import BacktestStorageMixin as _BacktestStorageMixin
else:
    # Runtime imports already done above
    pass

# SEC-I-12: single source of truth lives in backtest_service_config; this is a
# typed compatibility re-export (alias only, never rebound).
ALLOWED_DATA_SOURCES: Final[frozenset[str]] = _config.ALLOWED_DATA_SOURCES


def __getattr__(name: str) -> Any:
    if name == "_resolve_data_source":
        return lambda config: _config.resolve_data_source(RuntimeView(), config)
    if name == "_settings_data_source":
        return lambda: _config.settings_data_source(RuntimeView())
    from quant.services import backtest_service_compat as _c
    return getattr(_c, name)


class BacktestService(
    BacktestExecutionMixin, BacktestStorageMixin, BacktestAttributionMixin
):
    """Facade for replaceable V2, portfolio, and attribution runners."""
    def __init__(self, store: Any = None, runners: Mapping[str, object] | None = None) -> None:
        self._store: Any = store
        # Use the typed runner registry
        self.runners: dict[str, Any] = default_runners(runners)

    @property
    def store(self) -> Any:
        if self._store is None:
            self._store = build_run_store(
                str(globals().get("DB_PATH", _compat.DB_PATH))
            )
        return self._store

    def _runtime(self) -> RuntimeView:
        return self.runtime

    @property
    def runtime(self) -> RuntimeView:
        return RuntimeView()

    def _submit_to_store(self, *args: Any, **kwargs: Any) -> Any:
        return BacktestStorageMixin._submit_to_store(self, *args, **kwargs)

    def log_event(self, level: str, module: str, event: str, **kwargs: Any) -> None:
        # Delegate to runtime or store
        pass

    def run(self, config: dict[str, Any]) -> dict[str, Any]:
        return BacktestExecutionMixin.run(self, config)  # type: ignore

    def _run_v2(self, bars: Any, strategy_type: str, params: dict[str, Any],
                cash0: float, fee: float, slip: float, config: dict[str, Any],
                run_id_prefix: str) -> dict[str, Any]:
        return self.runners["v2"].run(self, bars, strategy_type, params, cash0, fee, slip, config, run_id_prefix)  # type: ignore[no-any-return]

    def _run_portfolio(self, config: dict[str, Any], run_id_prefix: str) -> dict[str, Any]:
        return self.runners["portfolio"].run(self, config, run_id_prefix)  # type: ignore[no-any-return]

    def compute_attribution(
        self,
        run_id: str,
        *,
        sector_map: dict[str, Any] | None = None,
        benchmark_code: str = "sh000001",
        runs_dir: str | None = None,
    ) -> dict[str, Any]:
        return self.runners["attribution"].compute(self, run_id, sector_map=sector_map, benchmark_code=benchmark_code, runs_dir=runs_dir)  # type: ignore[no-any-return]

    def run_with_attribution(
        self,
        config: dict[str, Any],
        *,
        factor_returns: dict[str, dict[str, float]] | None = None,
        attribution_dir: str | None = None,
        attach_to_run: bool = True,
    ) -> dict[str, Any]:
        return self.runners["attribution"].run_with(self, config, factor_returns=factor_returns, attribution_dir=attribution_dir, attach_to_run=attach_to_run)  # type: ignore[no-any-return]



_instance: BacktestService | None = None
_instance_lock = Lock()

def get_backtest_service() -> BacktestService:
    global _instance
    if _instance is None:
        with Lock():
            if _instance is None:
                _instance = BacktestService()
    return _instance
