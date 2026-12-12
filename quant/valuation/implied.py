"""市场隐含经营要求引擎（方案第十章）。

链路：市值 → 隐含利润 → 隐含收入 → 销量指数 → 产能需求 → CAPEX 压力；
产能约束失败则标记「不可实现」。
"""
from __future__ import annotations

from typing import Any


def _f(v: Any, default: float | None = None) -> float | None:
    if v is None or v == "":
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if x != x:  # NaN check
        return default
    return x


def run_implied_operating_requirements(
    *,
    market_cap: float | None,
    assumed_pe: float,
    profit: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    forecast: dict[str, Any] | None = None,
    max_utilization: float = 0.95,
) -> dict[str, Any]:
    """扩展反向估值链路，并与主估值并排输出。"""
    metrics = metrics or {}

    # 验证输入
    validation = _validate_inputs(market_cap, assumed_pe)
    if validation:
        return validation

    # 此处 market_cap 已通过验证，非 None 且 > 0
    assert market_cap is not None and market_cap > 0
    implied_profit = market_cap / assumed_pe
    base_profit = _f(profit.get("P4_normalized"))
    net_m = _f(metrics.get("net_margin_pct"))

    # 构建计算链
    chain = _build_initial_chain(market_cap, assumed_pe, implied_profit)
    implied_revenue = _compute_implied_revenue(chain, implied_profit, net_m)

    # 基期收入
    rev0 = _compute_rev0(forecast, base_profit, net_m)

    # 计算容量指标
    volume_index, capacity_need, realizable, realizability, capex_pressure = _compute_capacity_metrics(
        implied_revenue, rev0, max_utilization
    )

    # 扩展链路
    _extend_chain(chain, volume_index, capacity_need, realizable, realizability, capex_pressure, rev0, max_utilization)

    # 构建输出
    out = _build_output(
        market_cap, assumed_pe, implied_profit, implied_revenue,
        volume_index, capacity_need, capex_pressure, realizability, realizable, chain
    )

    # 添加 CAGR 和预期差距
    _add_cagr_and_gap(out, base_profit, implied_profit)

    # 添加可行性标签和警告
    _add_feasibility(out, realizability)

    return out


def _validate_inputs(market_cap: float | None, assumed_pe: float) -> dict[str, Any] | None:
    """验证输入参数。"""
    if market_cap is None or market_cap <= 0:
        return {
            "status": "N/A",
            "reason": "市值缺失",
            "model_code": "IMPLIED_OPS",
        }
    if assumed_pe <= 0:
        return {
            "status": "N/A",
            "reason": "假设PE非法",
            "model_code": "IMPLIED_OPS",
        }
    return None


def _build_initial_chain(market_cap: float, assumed_pe: float, implied_profit: float) -> list[dict[str, Any]]:
    """构建初始计算链。"""
    return [
        {
            "step": "market_cap",
            "label": "市值",
            "value": market_cap,
            "unit": "CNY",
        },
        {
            "step": "implied_profit",
            "label": "隐含利润",
            "value": implied_profit,
            "unit": "CNY",
            "formula": "market_cap / assumed_pe",
            "assumed_pe": assumed_pe,
        },
    ]


def _compute_implied_revenue(
    chain: list[dict[str, Any]], implied_profit: float, net_m: float | None
) -> float | None:
    """计算隐含收入。"""
    if net_m is not None and net_m > 0:
        implied_revenue = implied_profit / (net_m / 100.0)
        chain.append(
            {
                "step": "implied_revenue",
                "label": "隐含收入",
                "value": implied_revenue,
                "unit": "CNY",
                "formula": "implied_profit / (net_margin%)",
                "net_margin_pct": net_m,
            }
        )
        return implied_revenue
    chain.append(
        {
            "step": "implied_revenue",
            "label": "隐含收入",
            "value": None,
            "unit": "CNY",
            "reason": "缺净利率，无法从利润反推收入",
        }
    )
    return None


def _compute_rev0(
    forecast: dict[str, Any] | None, base_profit: float | None, net_m: float | None
) -> float | None:
    """计算基期收入。"""
    rev0 = _f((forecast or {}).get("anchor", {}).get("rev0"))
    if rev0 is None and base_profit is not None and net_m and net_m > 0:
        rev0 = base_profit / (net_m / 100.0)
    return rev0


def _compute_capacity_metrics(
    implied_revenue: float | None, rev0: float | None, max_utilization: float
) -> tuple[float | None, float | None, bool | None, str, float | None]:
    """计算容量相关指标。"""
    util_base = 1.0
    volume_index = None
    capacity_need = None
    realizable = None
    realizability = "UNKNOWN"
    capex_pressure = None

    if implied_revenue is not None and rev0 and rev0 > 0:
        volume_index = implied_revenue / rev0
        capacity_need = volume_index / max(util_base, 1e-6)
        capacity_available = max_utilization
        realizable = capacity_need <= capacity_available + 1e-9
        realizability = "FEASIBLE" if realizable else "UNREALIZABLE"
        capex_pressure = max(0.0, capacity_need - capacity_available)

    return volume_index, capacity_need, realizable, realizability, capex_pressure


def _extend_chain(
    chain: list[dict[str, Any]],
    volume_index: float | None,
    capacity_need: float | None,
    realizable: bool | None,
    realizability: str,
    capex_pressure: float | None,
    rev0: float | None,
    max_utilization: float,
) -> None:
    """扩展计算链路。"""
    del realizable
    if volume_index is not None:
        chain.append(
            {
                "step": "implied_volume_index",
                "label": "隐含销量/产出指数",
                "value": volume_index,
                "unit": "index",
                "formula": "implied_revenue / rev0",
                "rev0": rev0,
            }
        )
        chain.append(
            {
                "step": "implied_capacity_need",
                "label": "隐含产能需求指数",
                "value": capacity_need,
                "unit": "index",
                "formula": "volume_index / utilization_base",
                "utilization_base": 1.0,
            }
        )
        chain.append(
            {
                "step": "capacity_constraint",
                "label": "产能约束",
                "value": realizability,
                "capacity_available": max_utilization,
                "capacity_need": capacity_need,
                "max_utilization": max_utilization,
            }
        )
        chain.append(
            {
                "step": "implied_capex_pressure",
                "label": "隐含扩产/CAPEX 压力指数",
                "value": capex_pressure,
                "unit": "index",
                "note": "相对现有产能(1.0×max_util)的缺口；非绝对资本开支金额",
            }
        )


def _build_output(
    market_cap: float,
    assumed_pe: float,
    implied_profit: float,
    implied_revenue: float | None,
    volume_index: float | None,
    capacity_need: float | None,
    capex_pressure: float | None,
    realizability: str,
    realizable: bool | None,
    chain: list[dict[str, Any]],
) -> dict[str, Any]:
    """构建基础输出字典。"""
    return {
        "status": "PASS",
        "model_code": "IMPLIED_OPS",
        "market_cap": market_cap,
        "assumed_pe": assumed_pe,
        "implied_profit": implied_profit,
        "implied_revenue": implied_revenue,
        "implied_volume_index": volume_index,
        "implied_capacity_need": capacity_need,
        "implied_capex_pressure": capex_pressure,
        "realizability": realizability,
        "realizable": realizable,
        "chain": chain,
        "note": "市场隐含经营要求；产能以指数约束，绝对值需人工校准",
    }


def _add_cagr_and_gap(
    out: dict[str, Any], base_profit: float | None, implied_profit: float
) -> None:
    """添加 CAGR 和预期差距。"""
    if base_profit is not None and base_profit > 0:
        out["implied_cagr_3y"] = (implied_profit / base_profit) ** (1 / 3) - 1.0
        if implied_profit > base_profit * 1.15:
            out["expectation_gap"] = "预期偏高"
        elif implied_profit < base_profit * 0.85:
            out["expectation_gap"] = "预期偏低"
        else:
            out["expectation_gap"] = "预期大致匹配"
    else:
        out["warnings"] = ["基期利润≤0，跳过利润 CAGR"]


def _add_feasibility(out: dict[str, Any], realizability: str) -> None:
    """添加可行性标签和警告。"""
    if realizability == "UNREALIZABLE":
        out["warnings"] = list(out.get("warnings") or []) + [
            "产能约束失败：市价隐含的产出需求超过可达产能×利用率 → 预期不可实现"
        ]
        out["feasibility_label"] = "不可实现"
    elif realizability == "FEASIBLE":
        out["feasibility_label"] = "约束内可实现"
    else:
        out["feasibility_label"] = "未评估"


def enrich_reverse_with_implied(
    reverse: dict[str, Any],
    implied: dict[str, Any],
) -> dict[str, Any]:
    """把隐含经营链路挂到既有 reverse 结果上，保持兼容。"""
    out = dict(reverse or {})
    if not implied or implied.get("status") == "N/A":
        out["implied_ops"] = implied
        return out
    for key in (
        "implied_revenue",
        "implied_volume_index",
        "implied_capacity_need",
        "implied_capex_pressure",
        "realizability",
        "feasibility_label",
        "chain",
    ):
        if key in implied:
            out[key] = implied[key]
    if implied.get("expectation_gap") and not out.get("expectation_gap"):
        out["expectation_gap"] = implied["expectation_gap"]
    if implied.get("implied_cagr_3y") is not None and out.get("implied_cagr_3y") is None:
        out["implied_cagr_3y"] = implied["implied_cagr_3y"]
    warns = list(out.get("warnings") or [])
    for w in implied.get("warnings") or []:
        if w not in warns:
            warns.append(w)
    if warns:
        out["warnings"] = warns
    out["implied_ops"] = implied
    return out
