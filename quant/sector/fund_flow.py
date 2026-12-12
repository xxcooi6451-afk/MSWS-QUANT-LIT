"""板块分单资金的统一计算契约。

分单计算输入沿用调用方单位，不做隐式元/亿元换算；跨模块换算必须调用
``cny_to_yi`` / ``yi_to_cny``。任何分单缺失或非有限值都拒绝计算，避免把
未知资金静默当成零。
"""
from __future__ import annotations

import math
from typing import Any

FLOW_CONTRACT_VERSION = "main_xl_l_retail_m_s.v1"
CNY_PER_YI = 100_000_000.0


def _required_finite(value: Any, field: str) -> float:
    if value is None or value == "":
        raise ValueError(f"missing {field}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {field}: {value!r}")
    return number


def cny_to_yi(value_cny: Any) -> float:
    """显式把人民币元转换为亿元，拒绝缺失和非有限值。"""
    return _required_finite(value_cny, "value_cny") / CNY_PER_YI


def yi_to_cny(value_yi: Any) -> float:
    """显式把亿元转换为人民币元，拒绝缺失和非有限值。"""
    return _required_finite(value_yi, "value_yi") * CNY_PER_YI


def calculate_flow_breakdown(
    *,
    super_inflow: Any,
    big_inflow: Any,
    mid_inflow: Any,
    small_inflow: Any,
) -> dict[str, float]:
    """主力=超大+大，散户=中+小，并返回主散差。"""
    super_flow = _required_finite(super_inflow, "super_inflow")
    big_flow = _required_finite(big_inflow, "big_inflow")
    mid_flow = _required_finite(mid_inflow, "mid_inflow")
    small_flow = _required_finite(small_inflow, "small_inflow")
    main_flow = super_flow + big_flow
    retail_flow = mid_flow + small_flow
    return {
        "main_force_inflow": main_flow,
        "retail_inflow": retail_flow,
        "main_retail_diff": main_flow - retail_flow,
    }


__all__ = [
    "CNY_PER_YI",
    "FLOW_CONTRACT_VERSION",
    "calculate_flow_breakdown",
    "cny_to_yi",
    "yi_to_cny",
]
