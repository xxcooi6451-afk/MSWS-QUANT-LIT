"""Portfolio runner for BacktestService."""
from __future__ import annotations

from typing import Any

from quant.services.backtest_service_execution import BacktestExecutionMixin


class PortfolioRunner:
    """Route portfolio execution through a replaceable orchestration object."""

    def run(self, service: Any, config: dict[str, Any], run_id_prefix: str) -> dict[str, Any]:
        return BacktestExecutionMixin._run_portfolio(service, config, run_id_prefix)
