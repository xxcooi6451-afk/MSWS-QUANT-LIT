"""估值敏感性（阶段 C）：主模型 PE × 利润扰动网格。

不做多模型平均；仅对主 PE（或给定 base pe/profit）做二维表。
"""
from __future__ import annotations

from typing import Any


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _base_pe_and_profit(
    valuations: dict[str, Any],
    profit: dict[str, Any],
    forecast: dict[str, Any] | None = None,
) -> tuple[float | None, float | None, str]:
    pe_model = valuations.get("PE") or {}
    base_row = (pe_model.get("scenarios") or {}).get("base") or {}
    pe = _f(base_row.get("pe"))
    profit_base = _f(base_row.get("profit"))
    if profit_base is None:
        sc = ((forecast or {}).get("scenarios") or {}).get("base") or {}
        profit_base = _f(sc.get("np") or sc.get("profit"))
    if profit_base is None:
        profit_base = _f(profit.get("P4_normalized"))
    src = "PE.base"
    if pe is None:
        cycle = valuations.get("CYCLE_PE") or {}
        crow = (cycle.get("scenarios") or {}).get("base") or {}
        pe = _f(crow.get("pe"))
        if pe is not None:
            src = "CYCLE_PE.base"
            if profit_base is None:
                profit_base = _f(crow.get("profit"))
    return pe, profit_base, src


def build_pe_sensitivity(
    valuations: dict[str, Any],
    profit: dict[str, Any],
    forecast: dict[str, Any] | None = None,
    *,
    pe_shocks: tuple[float, ...] = (-0.2, -0.1, 0.0, 0.1, 0.2),
    profit_shocks: tuple[float, ...] = (-0.2, -0.1, 0.0, 0.1, 0.2),
) -> dict[str, Any]:
    """PE × 利润二维敏感性；单元格=股权价值。"""
    pe0, p0, src = _base_pe_and_profit(valuations, profit, forecast)
    if pe0 is None or pe0 <= 0 or p0 is None or p0 <= 0:
        return {
            "status": "N/A",
            "reason": "缺主 PE 或利润基础，无法做敏感性",
            "base_pe": pe0,
            "base_profit": p0,
            "source": src,
            "grid": [],
        }

    pe_labels = [f"PE{s:+.0%}" for s in pe_shocks]
    profit_labels = [f"利润{s:+.0%}" for s in profit_shocks]
    grid: list[dict[str, Any]] = []
    for ps, plab in zip(profit_shocks, profit_labels, strict=True):
        row_vals: list[float | None] = []
        for es in pe_shocks:
            pe = pe0 * (1.0 + es)
            pr = p0 * (1.0 + ps)
            row_vals.append(pe * pr if pe > 0 and pr > 0 else None)
        grid.append({"profit_shock": ps, "label": plab, "values": row_vals})

    return {
        "status": "PASS",
        "model": "PE",
        "source": src,
        "base_pe": pe0,
        "base_profit": p0,
        "base_equity": pe0 * p0,
        "pe_shocks": list(pe_shocks),
        "profit_shocks": list(profit_shocks),
        "pe_labels": pe_labels,
        "profit_labels": profit_labels,
        "grid": grid,
        "unit": "CNY",
        "note": "敏感性仅针对主 PE×利润；禁止与其他模型平均",
    }
