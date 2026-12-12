"""按通达信概念成分聚合 Tushare 个股资金；仅生成研究数据。"""
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from quant.analysis.tushare_fund_flow import (
    FLOW_FIELDS,
    _code6,
    _d8,
    _ymd,
)

SOURCE_THEME_AGGREGATE = "tushare_moneyflow+tdx_membership"


def _sum_present(rows: list[dict[str, Any]], field: str) -> float | None:
    if not rows:
        return None
    values: list[float] = []
    for row in rows:
        value = row.get(field)
        if value is None or value == "":
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        values.append(number)
    return sum(values)


def aggregate_theme_moneyflow(
    store: Any,
    stock_rows: Iterable[dict[str, Any]],
    trade_date: str,
    *,
    kind: str = "GN",
    max_members: int | None = None,
) -> list[dict[str, Any]]:
    """聚合概念成分资金，并显式报告成分覆盖率与缺失代码。"""
    d8 = _d8(trade_date)
    stock_by_code: dict[str, dict[str, Any]] = {}
    for row in stock_rows:
        code = _code6(row.get("code") or row.get("ts_code"))
        if code in stock_by_code:
            raise ValueError(f"duplicate stock row: {code}")
        if row.get("trade_date") is not None and _d8(row["trade_date"]) != d8:
            raise ValueError(f"stock row date does not match {_ymd(d8)}: {code}")
        stock_by_code[code] = row

    query = (
        "SELECT c.concept_id, c.name, c.kind, sc.code FROM concept c "
        "LEFT JOIN stock_concept sc ON sc.concept_id = c.concept_id "
        "WHERE c.kind = ? ORDER BY c.name, c.concept_id, sc.code"
    )
    concepts: dict[str, dict[str, Any]] = {}
    for record in store.conn.execute(query, (kind,)):
        slot = concepts.setdefault(record["concept_id"], {
            "concept_id": record["concept_id"],
            "name": record["name"],
            "kind": record["kind"],
            "codes": set(),
        })
        if record["code"]:
            slot["codes"].add(str(record["code"]))

    out: list[dict[str, Any]] = []
    for slot in concepts.values():
        codes = sorted(slot["codes"])
        n_members = len(codes)
        if max_members is not None and n_members > max_members:
            continue
        covered = [stock_by_code[code] for code in codes if code in stock_by_code]
        missing = [code for code in codes if code not in stock_by_code]
        item: dict[str, Any] = {
            "concept_id": slot["concept_id"],
            "name": slot["name"],
            "kind": slot["kind"],
            "trade_date": _ymd(d8),
            "n_members": n_members,
            "n_covered": len(covered),
            "coverage": len(covered) / n_members if n_members else 0.0,
            "missing_codes": missing,
            "is_complete": n_members > 0 and not missing,
            "source": SOURCE_THEME_AGGREGATE,
            "unit": "CNY",
        }
        for field in FLOW_FIELDS:
            item[field] = _sum_present(covered, field)
        out.append(item)
    out.sort(key=lambda row: (str(row["name"]), str(row["concept_id"])))
    return out


__all__ = ["SOURCE_THEME_AGGREGATE", "aggregate_theme_moneyflow"]
