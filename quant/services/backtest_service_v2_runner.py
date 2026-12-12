"""Engine V2 runner for BacktestService."""
from __future__ import annotations

from typing import Any

from quant.services.backtest_service_execution import BacktestExecutionMixin


class V2Runner:
    """Route V2 execution through a replaceable orchestration object."""

    def run(self, service: Any, bars: Any, strategy_type: str, params: dict[str, Any],
            cash0: float, fee: float, slip: float, config: dict[str, Any],
            run_id_prefix: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        return BacktestExecutionMixin._run_v2(
            service, bars, strategy_type, params, cash0, fee, slip,
            config, run_id_prefix)
