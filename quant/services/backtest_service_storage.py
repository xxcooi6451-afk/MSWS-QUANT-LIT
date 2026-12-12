"""RunStore persistence mixin for BacktestService."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from quant.backtest.hashes import (
    code_commit as _get_code_commit,
)
from quant.backtest.hashes import (
    config_hash as _compute_config_hash,
)
from quant.backtest.hashes import (
    environment_hash as _compute_environment_hash,
)
from quant.common.errors import QuantError
from quant.common.logging import log_event
from quant.store.run_store import RunStore

if TYPE_CHECKING:
    class _StorageHost(Protocol):
        """Protocol defining the host interface expected by storage mixin."""
        runtime: Any
        store: Any
        _submit_to_store: Any
        _runtime: Any
        _core: Any
        _parameter_hash: Any
        _bars_sha256: Any
        _derive_seed: Any
        RUNS_D: Any
        run_service: Any
        def log_event(self, level: str, module: str, event: str, **kwargs: Any) -> None: ...
else:
    class _StorageHost(Protocol):
        """Protocol defining the host interface expected by storage mixin."""
        runtime: Any
        store: Any
        _submit_to_store: Any
        _runtime: Any
        _core: Any
        _parameter_hash: Any
        _bars_sha256: Any
        _derive_seed: Any
        RUNS_D: Any
        run_service: Any
        def log_event(self, level: str, module: str, event: str, **kwargs: Any) -> None: ...


def build_run_store(path: str) -> RunStore:
    """Construct RunStore while preserving the legacy failure telemetry."""
    try:
        return RunStore(path)
    except QuantError as exc:
        log_event(
            level="error",
            module="backtest_service",
            event="store_init_quant_error",
            error=str(exc),
        )
        raise
    except Exception as exc:
        log_event(
            level="error",
            module="backtest_service",
            event="store_init_failed",
            error=str(exc),
        )
        raise


def _build_scenario(config: dict[str, Any], params: dict[str, Any], app: Any) -> dict[str, Any]:
    return {
        "cash": config.get("cash", 100000),
        "fee_rate": config.get("fee_rate", 0.0003),
        "slippage_rate": config.get("slippage_rate", 0.001),
        "strategy_type": config.get("type", "ma_cross"),
        "execution_timing": "next_open",
        "delay_bars": params.get("delay_bars", 1),
        "max_wait_bars": params.get("max_wait_bars", 10),
        "random_seed": (
            config.get("random_seed")
            if config.get("random_seed") is not None
            else app._derive_seed(config)
        ),
        "params": params,
    }


class BacktestStorageMixin(_StorageHost):
    def _submit_to_store(self, run_id: str, bars: Any, sig: Any, nav: Any, trades: Any, config: dict[str, Any], params: dict[str, Any], exe: Any) -> None:
        """Submit a V2 run to the store and optionally evaluate integrity."""
        del run_id, sig, nav, trades, exe
        app = self._runtime()
        scenario = _build_scenario(config, params, app)
        meta = {
            "strategy_id": config.get("strategy_id")
            or config.get("strategy_name", "ma_cross"),
            "strategy_version": config.get("strategy_version", "1.0.0"),
            "snapshot_id": config.get("_resolved_snapshot_id") or "UNKNOWN",
            "universe_id": config.get("universe_id"),
            "universe_version": config.get("universe_version", "UNKNOWN"),
            "parameter_hash": app._parameter_hash(params),
            "config_hash": _compute_config_hash(config),
            "environment_hash": _compute_environment_hash(),
            "code_commit": _get_code_commit(),
            "dataset_sha256": (config.get("dataset_sha256") or app._bars_sha256(bars)),
        }
        # Plan 3.5 F3: record the effective A-share rules so two runs with the
        # same metrics but different rules are distinguishable.
        from quant.backtest.trading_rules import collect_trading_rules, rules_hash

        trading_rules = collect_trading_rules(config=config)
        meta["trading_rules"] = trading_rules
        meta["trading_rules_hash"] = rules_hash(trading_rules)

        # Plan 3.5 F2: record where the data came from — provider / fetch time /
        # snapshot / content hash — so a run can be traced back to its input.
        from quant.backtest.data_provenance import (
            collect_data_provenance,
            provenance_hash,
        )

        provenance = collect_data_provenance(
            bars,
            provider=config.get("provider") or config.get("data_source"),
            source=config.get("source"),
            snapshot_id=meta.get("snapshot_id"),
            fetched_at=config.get("fetched_at"),
            dataset_sha256=meta.get("dataset_sha256"),
            cross_checked=config.get("cross_checked"),
            cross_check_report=config.get("cross_check_report"),
        )
        meta["data_provenance"] = provenance
        meta["data_provenance_hash"] = provenance_hash(provenance)
        stored_id = app.run_service.submit_run(
            self.store,
            scenario,
            bars,
            meta,
            signals_impl=lambda closes, short, long_: app._core.signals_ma(
                closes, short, long_
            ),
        )

        if config.get("evaluate_integrity") and stored_id:
            try:
                app.run_service.evaluate_run(self.store, stored_id)
            except app.QuantError as exc:
                app.log_event(
                    level="error",
                    module="backtest_service",
                    event="integrity_eval_quant_error",
                    run_id=stored_id,
                    error=str(exc),
                )
                raise
            except Exception as exc:
                app.log_event(
                    level="error",
                    module="backtest_service",
                    event="integrity_eval_failed",
                    run_id=stored_id,
                    error=str(exc),
                )
                raise
