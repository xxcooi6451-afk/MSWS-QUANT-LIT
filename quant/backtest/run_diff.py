"""S3: 任意两次回测结果的结构化 diff。

输入为 M6 风格 run dict（id/metrics/nav/trades/...）。
容差语义与 quant.backtest.runrecord.TOL 一致（默认 1e-6）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TOL = 1e-6


@dataclass(frozen=True)
class RunDiffReport:
    run_a: str
    run_b: str
    identical: bool
    metric_diffs: tuple[dict[str, Any], ...] = ()
    nav_diff: dict[str, Any] = field(default_factory=dict)
    trade_diff: dict[str, Any] = field(default_factory=dict)


def _trade_key(t: dict[str, Any]) -> str:
    return f"{t.get('date')}:{t.get('side')}:{t.get('qty', t.get('shares'))}"


def _diff_metrics(metrics_a: dict[str, Any], metrics_b: dict[str, Any], tol: float) -> tuple[dict[str, Any], ...]:
    diffs: list[dict[str, Any]] = []
    for metric in sorted(set(metrics_a) | set(metrics_b)):
        value_a = metrics_a.get(metric)
        value_b = metrics_b.get(metric)
        if value_a is None or value_b is None:
            diffs.append({"metric": metric, "a": value_a, "b": value_b,
                           "delta": None})
        elif abs(float(value_a) - float(value_b)) > tol:
            diffs.append({"metric": metric, "a": value_a, "b": value_b,
                           "delta": float(value_b) - float(value_a)})
    return tuple(diffs)


def _diff_nav(nav_a: list[float], nav_b: list[float]) -> tuple[list[float], dict[str, Any]]:
    points = min(len(nav_a), len(nav_b))
    deviations = [abs(nav_a[index] - nav_b[index]) for index in range(points)]
    summary: dict[str, Any] = {
        "points": points,
        "max_abs_deviation": max(deviations) if deviations else 0.0,
        "length_mismatch": len(nav_a) != len(nav_b),
    }
    return deviations, summary


def _diff_trades(trades_a: list[dict[str, Any]], trades_b: list[dict[str, Any]]) -> dict[str, Any]:
    keys_a = {_trade_key(trade) for trade in trades_a}
    keys_b = {_trade_key(trade) for trade in trades_b}
    return {
        "only_in_a": sorted(keys_a - keys_b),
        "only_in_b": sorted(keys_b - keys_a),
    }


def diff_runs(a: dict[str, Any], b: dict[str, Any], tol: float = TOL) -> RunDiffReport:
    metrics_a = a.get("metrics") or {}
    metrics_b = b.get("metrics") or {}
    metric_diffs = _diff_metrics(metrics_a, metrics_b, tol)

    nav_values_a = [float(value) for value in (a.get("nav") or [])]
    nav_values_b = [float(value) for value in (b.get("nav") or [])]
    deviations, nav_diff = _diff_nav(nav_values_a, nav_values_b)

    trade_diff = _diff_trades(a.get("trades") or [], b.get("trades") or [])

    identical = (not metric_diffs
                 and all(deviation <= tol for deviation in deviations)
                 and not nav_diff["length_mismatch"]
                 and not trade_diff["only_in_a"]
                 and not trade_diff["only_in_b"])
    return RunDiffReport(run_a=a.get("id", "?"), run_b=b.get("id", "?"),
                         identical=identical,
                         metric_diffs=metric_diffs,
                         nav_diff=nav_diff, trade_diff=trade_diff)
