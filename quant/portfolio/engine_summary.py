"""NAV, metrics, and result assembly for the portfolio engine."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .engine_types import PortfolioResult

if TYPE_CHECKING:
    from .engine_execution import PortfolioExecution


def factor_activity(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """统计各买入/卖出因子的生效笔数与占比（对标 abu 第 29 节可视化）。

    优先使用数量加权的 ``entry_factors`` / ``exit_factors``（同一 bar 多个
    因子同时开/平仓时按股数拆分）；没有加权信息时回落到单一名字字段。
    """
    entries: dict[str, int] = {}
    exits: dict[str, int] = {}
    entry_qty: dict[str, float] = {}
    exit_qty: dict[str, float] = {}
    for trade in trades:
        side = trade.get("side")
        if side == "buy":
            weights = trade.get("entry_factors")
            if not weights and trade.get("entry_factor"):
                weights = {trade["entry_factor"]: trade.get("qty", 0)}
            for name, qty in (weights or {}).items():
                entries[name] = entries.get(name, 0) + 1
                entry_qty[name] = entry_qty.get(name, 0.0) + float(qty)
        elif side == "sell":
            weights = trade.get("exit_factors")
            if not weights and trade.get("exit_factor"):
                weights = {trade["exit_factor"]: trade.get("qty", 0)}
            for name, qty in (weights or {}).items():
                exits[name] = exits.get(name, 0) + 1
                exit_qty[name] = exit_qty.get(name, 0.0) + float(qty)

    def _ratio(counts: dict[str, int] | dict[str, float]) -> dict[str, float]:
        total = sum(counts.values())
        if not total:
            return {}
        return {k: round(v / total, 4) for k, v in counts.items()}

    return {
        "entries": entries,
        "exits": exits,
        "entry_qty": {k: round(v, 2) for k, v in entry_qty.items()},
        "exit_qty": {k: round(v, 2) for k, v in exit_qty.items()},
        "entry_ratio": _ratio(entries),
        "exit_ratio": _ratio(exits),
        "entry_qty_ratio": _ratio(entry_qty),
        "exit_qty_ratio": _ratio(exit_qty),
    }


def append_nav(execution: PortfolioExecution, date: str, index: int) -> None:
    """Append close-marked portfolio NAV for one bar."""
    value = execution.cash + sum(
        execution.shares[sid] * execution.setup.bars_map[sid][index]["close"]
        for sid in execution.setup.sids
    )
    execution.nav.append({"date": date, "value": value})


def build_metrics(execution: PortfolioExecution) -> dict[str, Any]:
    """Build engine metrics without mutating execution state."""
    metrics: dict[str, Any] = {}
    if execution.setup.ledger is not None:
        metrics["ledger_equity"] = execution.setup.ledger.snapshot()["equity"]
    if execution.setup.risk_chain is not None:
        metrics["rejected"] = execution.rejected
    activity = factor_activity(execution.trades)
    if activity["entries"] or activity["exits"]:
        metrics["factor_activity"] = activity
    return metrics


def build_result(context: Any, engine_version: str, execution: PortfolioExecution) -> PortfolioResult:
    """Assemble the immutable public result from execution state."""
    return PortfolioResult(
        run_id=context.run_id,
        engine_version=engine_version,
        nav=tuple(execution.nav),
        trades=tuple(execution.trades),
        cancelled=tuple(execution.cancelled),
        metrics=build_metrics(execution),
    )
