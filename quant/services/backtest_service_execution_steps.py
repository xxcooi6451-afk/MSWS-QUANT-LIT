"""Focused execution steps used by the BacktestService execution mixin."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


def portfolio_params_for_record(port: dict[str, Any] | None) -> dict[str, Any]:
    """Convert portfolio configuration to a JSON-serializable description."""
    out: dict[str, Any] = {}
    for key, value in (port or {}).items():
        if key == "spec":
            out["spec"] = {
                "name": getattr(value, "name", None),
                "style": getattr(value, "style", None),
                "entries": [
                    getattr(entry, "name", None)
                    for entry in getattr(value, "entries", ())
                ],
                "exits": list(getattr(value, "exit_names", ()) or ()),
            }
        elif key == "strategies":
            out["strategies"] = [
                {"spec": getattr(spec, "name", None), "weight": weight}
                for spec, weight in (value or [])
            ]
        elif key == "risk_chain":
            plugins = value if isinstance(value, (list, tuple)) else [value]
            out["risk_chain"] = [
                dict(plugin)
                if isinstance(plugin, dict)
                else {
                    "name": getattr(plugin, "name", type(plugin).__name__),
                    "type": type(plugin).__name__,
                }
                for plugin in plugins
            ]
        else:
            out[key] = value
    return out


def _benchmark_nav(prepared: dict[str, Any], reference: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bench = prepared["fetch_fn"](
        "sh000001", reference[0]["date"], reference[-1]["date"]
    )
    if not bench:
        return []
    first_close = bench[0]["close"]
    return [
        {
            "date": row["date"],
            "value": prepared["cash0"] * row["close"] / first_close,
        }
        for row in bench
    ]


def _build_portfolio_record(
    app: Any,
    config: dict[str, Any],
    run_id_prefix: str,
    prepared: dict[str, Any],
    context: Any,
    result: Any,
    *,
    metrics: Any,
    bench_nav: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    ump_rejected: list[dict[str, Any]],
    ump_impact: Any,
    ump_model: Any,
) -> dict[str, Any]:
    from quant.portfolio.factor_attribution import factor_pnl_attribution

    attribution = factor_pnl_attribution([dict(row) for row in result.trades])
    has_attribution = bool(
        attribution["by_entry_factor"] or attribution["by_exit_factor"]
    )
    default_strategy = (
        "ML 选股"
        if (prepared["port"] or {}).get("mode") == "ml_selection"
        else "组合等权"
    )
    return {
        "id": run_id_prefix,
        "symbol": ",".join(prepared["codes"]),
        "start": prepared["start"],
        "end": prepared["end"],
        "strategy": config.get("strategy_name", default_strategy),
        "strategy_type": "portfolio",
        "params": {"portfolio": portfolio_params_for_record(prepared["port"])},
        "cash": prepared["cash0"],
        "fee": prepared["fee"],
        "slippage": prepared["slip"],
        "engine_version": "portfolio",
        "execution_timing": context.execution_policy.timing,
        "portfolio_engine_version": result.engine_version,
        "data_source": prepared["data_source"],
        "metrics": app._perf_to_dict(metrics),
        "nav": [dict(row) for row in result.nav],
        "bench": bench_nav,
        "trades": [dict(row) for row in result.trades],
        "cancelled": [dict(row) for row in result.cancelled],
        "rejected": rejected,
        "ump_enabled": bool((prepared["port"] or {}).get("ump")),
        "ump_rejected": ump_rejected,
        "ump_impact": ump_impact,
        "ump_model": ump_model,
        "factor_attribution": attribution if has_attribution else None,
        "known_biases": app.build_known_biases(slippage_rate=prepared["slip"]),
        "created": int(time.time()),
    }


def finalize_portfolio_run(
    app: Any,
    config: dict[str, Any],
    run_id_prefix: str,
    prepared: dict[str, Any],
    context: Any,
    result: Any,
    *,
    ump_baseline: Any,
    ump_impact_fn: Any,
    ump_model_fn: Any,
) -> dict[str, Any]:
    reference = next(iter(prepared["bars_map"].values()))
    nav = [dict(row) for row in result.nav]
    bench_nav = _benchmark_nav(prepared, reference)
    metrics = app.PerformanceEngine.compute(nav, bench_nav)
    rejected = [dict(row) for row in (result.metrics.get("rejected") or ())]
    ump_rejected = [row for row in rejected if row.get("plugin") == "ump_main"]
    ump_impact = ump_impact_fn(
        app, ump_baseline, metrics, bench_nav, len(ump_rejected)
    )
    record = _build_portfolio_record(
        app,
        config,
        run_id_prefix,
        prepared,
        context,
        result,
        metrics=metrics,
        bench_nav=bench_nav,
        rejected=rejected,
        ump_rejected=ump_rejected,
        ump_impact=ump_impact,
        ump_model=ump_model_fn(prepared),
    )
    app.log_event(
        level="info",
        module="backtest_service",
        event="portfolio_run_completed",
        run_id=run_id_prefix,
        codes=len(prepared["codes"]),
        bars=len(reference),
    )
    if (prepared["port"] or {}).get("mode") == "ml_selection":
        record["ml_diagnostics"] = prepared["ml_diagnostics"]
    app._js(Path(app.RUNS_D) / f"{run_id_prefix}.json", record)
    return record


def run_assembled(
    mixin: Any, config: dict[str, Any], run_id_prefix: str
) -> dict[str, Any]:
    """Resolve an assembled strategy, then execute the portfolio path."""
    from quant.backtest.strategies.assembled_presets import resolve_assembled
    from quant.exceptions import ConfigurationError

    port: dict[str, Any] = dict(config.get("portfolio") or {})
    code = (config.get("code") or "").strip()
    if not port.get("codes"):
        if not code:
            raise ConfigurationError(
                "engine_version='assembled' 需提供 code 或 portfolio.codes"
            )
        app = mixin._runtime()
        port["codes"] = [app._core.norm_code(code)]

    assembled_name = config.get("assembled_name")
    if not assembled_name and isinstance(config.get("assembled"), str):
        assembled_name = config.get("assembled")
    spec, book = resolve_assembled(
        assembled_name=assembled_name,
        spec_payload=config.get("spec"),
        strategy_weights=config.get("strategy_weights"),
    )
    port.pop("strategy_name", None)
    if book is not None:
        port["strategies"] = book
        port.pop("spec", None)
        strategy_label = "assembled_book"
    else:
        port["spec"] = spec
        port.pop("strategies", None)
        strategy_label = spec.name if spec is not None else "assembled"

    next_config: dict[str, Any] = dict(config)
    next_config["portfolio"] = port
    next_config["engine_version"] = "portfolio"
    next_config["strategy_name"] = assembled_name or strategy_label
    record = mixin._run_portfolio(next_config, run_id_prefix)
    assert isinstance(record, dict)
    record["engine_version"] = "assembled"
    record["strategy_type"] = "assembled"
    record["assembled"] = {
        "name": next_config["strategy_name"],
        "kind": "book" if book is not None else "single",
    }
    return record


def compute_dual_diff(
    t_legacy: Any,
    t_v2: Any,
    n_legacy: Any,
    n_v2: Any,
    m_legacy: Any,
    m_v2: Any,
) -> dict[str, Any]:
    del n_legacy, n_v2
    diff: dict[str, Any] = {}
    if len(t_legacy) != len(t_v2):
        diff["trades_count"] = {
            "legacy": len(t_legacy),
            "next_open": len(t_v2),
            "gap": len(t_v2) - len(t_legacy),
        }
    if abs(m_legacy.total_return - m_v2.total_return) > 0.01:
        diff["total_return"] = {
            "legacy": m_legacy.total_return,
            "next_open": m_v2.total_return,
        }
    if abs(m_legacy.annual_return - m_v2.annual_return) > 0.01:
        diff["annual_return"] = {
            "legacy": m_legacy.annual_return,
            "next_open": m_v2.annual_return,
        }
    if not diff:
        diff["status"] = "aligned"
    return diff


def run_dual_track(
    app: Any,
    bars: Any,
    bench_nav: Any,
    cash0: float,
    fee: float,
    slip: float,
    strategy_type: str,
    params: dict[str, Any],
    run_id_prefix: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    from quant.backtest.legacy_engine import run_legacy

    legacy_signals = app.generate_signals(bars, strategy_type, params)
    nav_legacy, trades_legacy = run_legacy(bars, legacy_signals, cash0, fee, slip)
    metrics_legacy = app.PerformanceEngine.compute(nav_legacy, bench_nav)
    cost = app.CostPolicy(fee_rate=fee, slippage_rate=slip)
    execution = app.ExecutionPolicy(
        timing="next_open",
        delay_bars=params.get("delay_bars", 1),
        max_wait_bars=params.get("max_wait_bars", 10),
    )
    signals_v2 = app.generate_signals(bars, strategy_type, params)
    nav_v2, trades_v2 = app.run_next_open(bars, signals_v2, cost, execution, cash0)
    metrics_v2 = app.PerformanceEngine.compute(nav_v2, bench_nav)
    diff = compute_dual_diff(
        trades_legacy, trades_v2, nav_legacy, nav_v2, metrics_legacy, metrics_v2
    )
    record: dict[str, Any] = {
        "id": run_id_prefix,
        "symbol": config.get("code", ""),
        "strategy_type": strategy_type,
        "params": params,
        "engine_version": "dual_track",
        "execution_timing": "same_bar_close+next_open",
        "legacy": {
            "metrics": app._perf_to_dict(metrics_legacy),
            "trades_count": len(trades_legacy),
        },
        "next_open": {
            "metrics": app._perf_to_dict(metrics_v2),
            "trades_count": len(trades_v2),
        },
        "diff": diff,
        "dual_track": True,
        "known_biases": app.build_known_biases(slippage_rate=slip),
    }
    app._js(Path(app.RUNS_D) / f"{run_id_prefix}_dual.json", record)
    return record
