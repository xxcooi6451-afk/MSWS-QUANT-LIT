"""Default runner registry for BacktestService."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from quant.services.backtest_service_attribution_runner import AttributionRunner
from quant.services.backtest_service_portfolio_runner import PortfolioRunner
from quant.services.backtest_service_v2_runner import V2Runner


class RunnerV2(Protocol):
    def run(self, service: Any, bars: Any, strategy_type: str, params: dict[str, Any],
            cash0: float, fee: float, slip: float, config: dict[str, Any],
            run_id_prefix: str) -> dict[str, Any]: ...


class RunnerPortfolio(Protocol):
    def run(self, service: Any, config: dict[str, Any], run_id_prefix: str) -> dict[str, Any]: ...


class RunnerAttribution(Protocol):
    def compute(self, service: Any, run_id: str, *,
                sector_map: dict[str, Any] | None = None,
                benchmark_code: str = "sh000001",
                runs_dir: str | None = None) -> dict[str, Any]: ...

    def run_with(self, service: Any, config: dict[str, Any], *,
                 factor_returns: dict[str, dict[str, float]] | None = None,
                 attribution_dir: str | None = None,
                 attach_to_run: bool = True) -> dict[str, Any]: ...


RunnerDict = dict[str, Any]


def default_runners(overrides: Mapping[str, object] | None = None) -> dict[str, Any]:
    """Build the standard runner registry with optional test overrides."""
    return {
        "v2": V2Runner(),
        "portfolio": PortfolioRunner(),
        "attribution": AttributionRunner(),
        **(overrides or {}),
    }
