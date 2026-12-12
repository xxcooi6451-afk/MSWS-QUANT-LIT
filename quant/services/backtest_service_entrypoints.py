"""Compatibility entrypoints re-exported by the BacktestService facade."""
from __future__ import annotations

from typing import Any

from quant.services.backtest_service_reporting import (
    render_unified_dashboard as _render_unified_dashboard,
)
from quant.services.backtest_service_reporting import (
    run_walk_forward as _run_walk_forward,
)
from quant.services.backtest_service_runtime_view import RuntimeView


def run_with_attribution(config: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Run a backtest through the shared service singleton with attribution."""
    from quant.services.backtest_service import get_backtest_service

    return get_backtest_service().run_with_attribution(config, **kwargs)


def run_walk_forward(config: dict[str, Any], **wf_kwargs: Any) -> dict[str, Any]:
    """Run walk-forward analysis with reporting artifacts."""
    return _run_walk_forward(config, runtime=RuntimeView(), **wf_kwargs)


def render_unified_dashboard(**kwargs: Any) -> str:
    """Render the unified backtest dashboard."""
    return _render_unified_dashboard(runtime=RuntimeView(), **kwargs)
