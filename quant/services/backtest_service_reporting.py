"""Walk-forward and unified-dashboard reporting for BacktestService."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def perf_to_dict(metrics: Any) -> dict[str, Any]:
    """Convert PerformanceMetrics to the frontend-compatible shape."""
    return {
        "total_return": metrics.total_return,
        "annual_return": metrics.annual_return,
        "max_drawdown": metrics.max_drawdown,
        "sharpe": metrics.sharpe,
        "win_rate": metrics.win_rate,
        "days": metrics.days,
        "final_value": metrics.final_value,
        "benchmark_return": metrics.benchmark_return,
    }


def run_walk_forward(config: dict[str, Any], *, runtime: Any, **wf_kwargs: Any) -> dict[str, Any]:
    """Run walk-forward analysis and generate its dashboard and report."""
    app = runtime
    from quant.backtest.walk_forward import walk_forward

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_dir = (Path(app.RUNS_D) / ".." / "wf" / timestamp).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    persist_dir = wf_kwargs.pop("persist_dir", base_dir / "json")
    dashboard_dir = wf_kwargs.pop("dashboard_dir", base_dir / "charts")
    report_path = wf_kwargs.pop("report_path", base_dir / "report.html")
    result = walk_forward(config, persist_dir=persist_dir, **wf_kwargs)

    try:
        from quant.backtest.wf_visualizer import render_wf_dashboard
        render_wf_dashboard(result, dashboard_dir)
    except Exception as exc:
        log.warning("[WF] dashboard generation failed: %s", exc)
    try:
        from quant.backtest.wf_report import render_wf_html
        render_wf_html(result, report_path)
    except Exception as exc:
        log.warning("[WF] HTML report generation failed: %s", exc)

    return {
        "result": result.to_dict(),
        "dashboard_path": str(dashboard_dir),
        "report_path": str(report_path),
    }


def _unified_inputs(app: Any, run_id: str | None, wf_config: dict[str, Any] | None,
                    mfa_config: dict[str, Any] | None,
                    strategy_runs: list[Any] | None, similarity_config: dict[str, Any] | None
                    ) -> tuple[Any, Any, Any]:
    wf_result: Any = None
    mfa_result: Any = None
    similarity_analysis: Any = None

    if run_id:
        run_path = Path(app.RUNS_D) / f"{run_id}.json"
        if not run_path.exists():
            raise FileNotFoundError(f"run not found: {run_id}")
        with open(run_path, encoding="utf-8") as f:
            json.load(f)
        try:
            service = app.BacktestService()
            mfa_result = service.compute_attribution(
                run_id, sector_map=None, benchmark_code="sh000001")
        except Exception as exc:
            log.warning("[unified] MFA from run_id=%s failed: %s", run_id, exc)

    if wf_config:
        try:
            from quant.backtest.walk_forward import walk_forward
            wf_result = walk_forward(wf_config)
        except Exception as exc:
            log.warning("[unified] WF run failed: %s", exc)

    if similarity_config:
        try:
            from quant.backtest.kline_similarity import analyze_wf_similarity
            similarity_analysis = analyze_wf_similarity(**similarity_config)
        except Exception as exc:
            log.warning("[unified] similarity analysis failed: %s", exc)
    return wf_result, mfa_result, similarity_analysis


def _unified_output_path(app: Any, output_path: str | None) -> Path:
    if output_path:
        return Path(output_path)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(app.DEPLOY_DIR) / "dashboard" / f"{timestamp}.html"


def render_unified_dashboard(
    *,
    runtime: Any,
    run_id: str | None = None,
    wf_config: dict[str, Any] | None = None,
    mfa_config: dict[str, Any] | None = None,
    strategy_runs: list[Any] | None = None,
    output_path: str | None = None,
    similarity_config: dict[str, Any] | None = None,
) -> str:
    """Render one HTML dashboard combining WF, MFA, and strategy results."""
    app = runtime
    from quant.backtest.unified_dashboard import render_unified_dashboard
    wf_result, mfa_result, similarity_analysis = _unified_inputs(
        app, run_id, wf_config, mfa_config, strategy_runs,
        similarity_config)
    output = _unified_output_path(app, output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result_path = render_unified_dashboard(
        wf_result=wf_result,
        mfa_result=mfa_result,
        strategy_runs=strategy_runs,
        output_path=output,
        title="量化回测统一看板",
        similarity_analysis=similarity_analysis,
    )
    return str(result_path)
