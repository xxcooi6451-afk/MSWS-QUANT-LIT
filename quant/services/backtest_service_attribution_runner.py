"""Attribution runner for BacktestService."""
from __future__ import annotations

from typing import Any

from quant.services.backtest_service_attribution import BacktestAttributionMixin


class AttributionRunner:
    """Route Brinson and MFA attribution through a replaceable object."""

    def compute(self, service: Any, run_id: str, *, sector_map: dict[str, Any] | None = None,
                benchmark_code: str = "sh000001",
                runs_dir: str | None = None) -> Any:
        return BacktestAttributionMixin.compute_attribution(
            service, run_id, sector_map=sector_map,
            benchmark_code=benchmark_code, runs_dir=runs_dir)

    def run_with(self, service: Any, config: dict[str, Any], *, factor_returns: dict[str, dict[str, float]] | None = None,
                 attribution_dir: str | None = None,
                 attach_to_run: bool = True) -> Any:
        return BacktestAttributionMixin.run_with_attribution(
            service, config, factor_returns=factor_returns,
            attribution_dir=attribution_dir, attach_to_run=attach_to_run)
