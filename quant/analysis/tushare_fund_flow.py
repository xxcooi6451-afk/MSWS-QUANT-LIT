"""Tushare 个股分单资金的标准化。

Tushare ``moneyflow`` 的金额字段单位为万元；本模块统一输出元，不发起网络请求。
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable
from datetime import datetime
from typing import Any

SOURCE_TUSHARE = "tushare_moneyflow"
FLOW_FIELDS = (
    "net_inflow",
    "super_inflow",
    "big_inflow",
    "mid_inflow",
    "small_inflow",
    "large_force_inflow",
)
_ORDER_FIELDS = {
    "sm": "small_inflow",
    "md": "mid_inflow",
    "lg": "big_inflow",
    "elg": "super_inflow",
}


def _d8(value: Any) -> str:
    raw = str(value or "").strip().removesuffix(".0")
    digits = re.sub(r"\D", "", raw)[:8]
    if len(digits) != 8:
        raise ValueError(f"invalid trade_date: {value!r}")
    try:
        datetime.strptime(digits, "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"invalid trade_date: {value!r}") from exc
    return digits


def _ymd(value: Any) -> str:
    d8 = _d8(value)
    return f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"


def _code6(value: Any) -> str:
    raw = str(value or "").strip().removesuffix(".0")
    digits = "".join(char for char in raw if char.isdigit())
    if len(digits) < 6:
        raise ValueError(f"invalid stock code: {value!r}")
    return digits[-6:]


def _wan_to_cny(value: Any, field: str, code: str) -> float:
    if value is None or value == "":
        raise ValueError(f"missing {field} for {code}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field} for {code}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {field} for {code}: {value!r}")
    return number * 10_000.0


def normalize_moneyflow_rows(
    rows: Iterable[dict[str, Any]], trade_date: str
) -> list[dict[str, Any]]:
    """将 Tushare 原始行转换为统一的 CNY 分单资金记录。"""
    d8 = _d8(trade_date)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in rows:
        code = _code6(raw.get("ts_code") or raw.get("code"))
        if code in seen:
            raise ValueError(f"duplicate stock row: {code}")
        seen.add(code)
        if "trade_date" not in raw:
            raise ValueError(f"missing trade_date for {code}")
        if _d8(raw.get("trade_date")) != d8:
            raise ValueError(
                f"row date {raw.get('trade_date')!r} does not match {_ymd(d8)} "
                f"for {code}"
            )

        item: dict[str, Any] = {
            "code": code,
            "trade_date": _ymd(d8),
            "source": SOURCE_TUSHARE,
            "unit": "CNY",
        }
        for prefix, target in _ORDER_FIELDS.items():
            bought = _wan_to_cny(raw.get(f"buy_{prefix}_amount"), prefix, code)
            sold = _wan_to_cny(raw.get(f"sell_{prefix}_amount"), prefix, code)
            item[target] = bought - sold
        item["net_inflow"] = sum(
            item[field]
            for field in (
                "small_inflow", "mid_inflow", "big_inflow", "super_inflow",
            )
        )
        item["large_force_inflow"] = item["super_inflow"] + item["big_inflow"]
        out.append(item)
    out.sort(key=lambda row: row["code"])
    return out


__all__ = ["FLOW_FIELDS", "SOURCE_TUSHARE", "normalize_moneyflow_rows"]
