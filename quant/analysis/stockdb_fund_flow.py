"""StockDB 本地个股分单资金、通达信概念聚合与东财对账。

本模块只生成研究数据，不向题材评分或交易信号写回。本地 ``rd.资金流``
接口的 ``*_net`` 字段单位已经是元，不做二次单位换算。
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from quant.sector.fund_flow import calculate_flow_breakdown

SOURCE_STOCKDB = "stockdb_moneyflow"
SOURCE_TDX_AGG = "stockdb_moneyflow+tdx_GN"
DIRECTION_SCHEMA_VERSION = "fund_direction_v1"
# 净额类：normalize 后必有，可整表求和
FLOW_FIELDS = (
    "net_inflow",
    "super_inflow",
    "big_inflow",
    "mid_inflow",
    "small_inflow",
    "main_force_inflow",
    "retail_inflow",
    "large_force_inflow",
    "main_force_diff",
)
# 流入/流出：个股有则求和；概念层用于方向画像
DIRECTION_FIELDS = (
    "main_in",
    "main_out",
    "retail_in",
    "retail_out",
)
AMOUNT_FIELDS = {
    "main_net": "net_inflow",
    "jumbo_net": "super_inflow",
    "big_net": "big_inflow",
    "mid_net": "mid_inflow",
    "small_net": "small_inflow",
}
# flow_bias 阈值：|bias| < 此值 → balanced
FLOW_BIAS_BALANCED = 0.05


class StockDBFundFlowError(RuntimeError):
    """StockDB 资金数据不可信或接口调用失败。"""


def _d8(value: Any) -> str:
    raw = str(value or "").strip()
    raw = raw.removesuffix(".0")
    digits = re.sub(r"\D", "", raw)
    if len(digits) < 8:
        raise StockDBFundFlowError(f"invalid trade_date: {value!r}")
    digits = digits[:8]
    try:
        datetime.strptime(digits, "%Y%m%d")
    except ValueError as exc:
        raise StockDBFundFlowError(f"invalid trade_date: {value!r}") from exc
    return digits


def _ymd(value: Any) -> str:
    value = _d8(value)
    return f"{value[:4]}-{value[4:6]}-{value[6:8]}"


def _code6(value: Any) -> str:
    raw = str(value or "").strip()
    raw = raw.removesuffix(".0")
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) < 6:
        raise StockDBFundFlowError(f"invalid stock code: {value!r}")
    return digits[-6:]


def _finite(value: Any, field: str) -> float:
    if value is None or value == "":
        raise StockDBFundFlowError(f"missing {field}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise StockDBFundFlowError(f"invalid {field}: {value!r}") from exc
    if not math.isfinite(number):
        raise StockDBFundFlowError(f"non-finite {field}: {value!r}")
    return number


def _optional_finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _records(frame: Any) -> list[dict[str, Any]]:
    if frame is None:
        return []
    if isinstance(frame, dict):
        if frame.get("error"):
            raise StockDBFundFlowError(str(frame["error"]))
        if frame.get("code") or frame.get("sec_code"):
            return [dict(frame)]
        for key in ("data", "items", "rows"):
            if key in frame:
                return _records(frame[key])
        raise StockDBFundFlowError("unexpected StockDB dict response")
    if hasattr(frame, "to_dict"):
        try:
            return list(frame.to_dict("records"))
        except TypeError:
            pass
    if isinstance(frame, (list, tuple)):
        records: list[dict[str, Any]] = []
        for row in frame:
            if isinstance(row, dict):
                records.append(dict(row))
            elif (
                isinstance(row, (list, tuple)) and len(row) == 2
                and isinstance(row[1], dict)
            ):
                # rd.get("资金流", "000001,600000", date) 的 [[key, dict]]。
                records.append(dict(row[1]))
            else:
                raise StockDBFundFlowError("unexpected StockDB row structure")
        return records
    raise StockDBFundFlowError(f"unexpected StockDB response: {type(frame).__name__}")


def fetch_stockdb_moneyflow(
    rd: Any,
    codes: Iterable[str],
    trade_date: str,
    *,
    chunk_size: int = 100,
    retries: int = 2,
    retry_backoff: float = 0.5,
    request_interval: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按代码块读取本地 ``资金流`` 表；失败整块重试。"""
    d8 = _d8(trade_date)
    if not 1 <= chunk_size <= 500:
        raise ValueError("chunk_size must be between 1 and 500")
    if retries < 0:
        raise ValueError("retries must be >= 0")
    uniq: list[str] = []
    seen: set[str] = set()
    for value in codes:
        code = _code6(value)
        if code not in seen:
            seen.add(code)
            uniq.append(code)
    chunks = [uniq[i:i + chunk_size] for i in range(0, len(uniq), chunk_size)]
    rows: list[dict[str, Any]] = []
    empty_chunks = 0
    request_count = 0
    for index, chunk in enumerate(chunks):
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                request_count += 1
                query = rd.get("资金流", ",".join(chunk), d8)
                response = query.do() if hasattr(query, "do") else query
                page = _records(response)
                rows.extend(page)
                if not page:
                    empty_chunks += 1
                last_error = None
                break
            except Exception as exc:  # SDK uses several network/runtime types.
                last_error = exc
                if attempt < retries:
                    sleep_fn(retry_backoff * (2 ** attempt))
        if last_error is not None:
            raise StockDBFundFlowError(
                f"StockDB moneyflow failed for chunk {index + 1}/{len(chunks)} "
                f"({chunk[0]}..{chunk[-1]}): {last_error}"
            ) from last_error
        if request_interval > 0 and index + 1 < len(chunks):
            sleep_fn(request_interval)
    meta = {
        "source": SOURCE_STOCKDB,
        "trade_date": _ymd(d8),
        "requested_stocks": len(uniq),
        "rows": len(rows),
        "chunks": len(chunks),
        "empty_chunks": empty_chunks,
        "requests": request_count,
        "chunk_size": chunk_size,
        "retries": retries,
        "transport": "local_rd",
        "table": "资金流",
        "raw_amount_unit": "CNY",
        "complete": len(chunks) > 0 and empty_chunks == 0,
    }
    return rows, meta


def normalize_stockdb_rows(
    rows: Iterable[dict[str, Any]], trade_date: str
) -> list[dict[str, Any]]:
    """校验本地元字段，分别计算主力与散户分单净额。"""
    d8 = _d8(trade_date)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in rows:
        code = _code6(raw.get("sec_code") or raw.get("code") or raw.get("ts_code"))
        if code in seen:
            raise StockDBFundFlowError(f"duplicate stock code: {code}")
        seen.add(code)
        row_date = raw.get("date") or raw.get("trade_date")
        if row_date is None:
            raise StockDBFundFlowError(f"missing date for {code}")
        if _d8(row_date) != d8:
            raise StockDBFundFlowError(
                f"row date {row_date!r} does not match {_ymd(d8)} for {code}"
            )
        item: dict[str, Any] = {
            "code": code,
            "trade_date": _ymd(d8),
            "source": SOURCE_STOCKDB,
            "unit": "CNY",
        }
        for source_field, target_field in AMOUNT_FIELDS.items():
            if source_field not in raw:
                raise StockDBFundFlowError(f"missing {source_field} for {code}")
            item[target_field] = _finite(raw.get(source_field), source_field)
        flows = calculate_flow_breakdown(
            super_inflow=item["super_inflow"],
            big_inflow=item["big_inflow"],
            mid_inflow=item["mid_inflow"],
            small_inflow=item["small_inflow"],
        )
        item["main_force_inflow"] = flows["main_force_inflow"]
        item["retail_inflow"] = flows["retail_inflow"]
        # 兼容既有东财对账字段；不再用它代替含义更明确的主力字段。
        item["large_force_inflow"] = item["main_force_inflow"]
        item["main_force_diff"] = item["net_inflow"] - item["main_force_inflow"]
        for field in ("main_in", "main_out", "retail_in", "retail_out"):
            if field in raw:
                item[field] = _optional_finite(raw.get(field))
        if "change_pct" in raw:
            item["change_pct"] = _optional_finite(raw.get("change_pct"))
        out.append(item)
    out.sort(key=lambda row: row["code"])
    return out


def attach_flow_direction(row: dict[str, Any]) -> dict[str, Any]:
    """由 main_in/main_out 派生资金方向；缺字段则 direction=unknown。"""
    main_in = _optional_finite(row.get("main_in"))
    main_out = _optional_finite(row.get("main_out"))
    if main_in is None or main_out is None:
        row["flow_bias"] = None
        row["flow_direction"] = "unknown"
        row["in_out_intensity"] = None
        return row
    intensity = float(main_in) + float(main_out)
    row["in_out_intensity"] = intensity
    if intensity <= 0:
        row["flow_bias"] = 0.0
        row["flow_direction"] = "balanced"
        return row
    bias = float(main_in) / intensity - 0.5
    row["flow_bias"] = round(bias, 6)
    if abs(bias) < FLOW_BIAS_BALANCED:
        row["flow_direction"] = "balanced"
    elif bias > 0:
        row["flow_direction"] = "inflow"
    else:
        row["flow_direction"] = "outflow"
    return row


def _sum_optional_field(rows: list[dict[str, Any]], field: str) -> tuple[float | None, int]:
    """对有限值求和；返回 (合计或 None, 有值条数)。"""
    values = [_optional_finite(row.get(field)) for row in rows]
    present = [v for v in values if v is not None]
    if not present:
        return None, 0
    return float(sum(present)), len(present)


def aggregate_tdx_concepts(
    stock_rows: Iterable[dict[str, Any]],
    concept_db: str | Path,
    trade_date: str,
    *,
    kind: str = "GN",
    point_in_time: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按通达信个股—概念/行业关系求和；历史研究可强制使用时点快照。

    kind=GN → L2 概念；kind=HY → L1 行业。
    多成分重叠时金额会放大，仅供相对比较（meta.multi_membership_overlap）。
    """
    path = Path(concept_db)
    if not path.is_file():
        raise StockDBFundFlowError(f"concept database not found: {path}")
    kind_u = str(kind or "GN").upper()
    if kind_u not in {"GN", "HY"}:
        raise StockDBFundFlowError(f"unsupported membership kind: {kind!r}")
    d8 = _d8(trade_date)
    stock_by_code = {str(row["code"]): row for row in stock_rows}
    from quant.data.tdx_concept_store import TdxConceptStore

    as_of = _ymd(d8) if point_in_time else None
    with TdxConceptStore(path) as store:
        snapshot = store.snapshot_at(as_of) if as_of is not None else None
        membership_rows = store.concept_membership_rows(kind=kind_u, as_of=as_of)

    source_tag = f"stockdb_moneyflow+tdx_{kind_u}"
    members: dict[str, dict[str, Any]] = {}
    for row in membership_rows:
        slot = members.setdefault(row["concept_id"], {
            "concept_id": row["concept_id"],
            "name": row["name"],
            "kind": row["kind"],
            "declared_member_count": int(row["declared_count"] or 0),
            "codes": set(),
        })
        if row["code"]:
            slot["codes"].add(str(row["code"]))

    out: list[dict[str, Any]] = []
    direction_covered_concepts = 0
    for slot in members.values():
        codes = sorted(slot.pop("codes"))
        covered = [stock_by_code[code] for code in codes if code in stock_by_code]
        missing = [code for code in codes if code not in stock_by_code]
        member_count = len(codes)
        row: dict[str, Any] = {
            **slot,
            "trade_date": _ymd(d8),
            "member_count": member_count,
            "covered_members": len(covered),
            "missing_members": len(missing),
            "coverage_rate": (
                round(len(covered) / member_count, 6) if member_count else 0.0
            ),
            "missing_codes": missing,
            "source": source_tag,
            "unit": "CNY",
            "layer": "L2" if kind_u == "GN" else "L1",
        }
        for field in FLOW_FIELDS:
            row[field] = (
                sum(float(item[field]) for item in covered) if covered else None
            )
        in_out_hits = 0
        for field in DIRECTION_FIELDS:
            total, n_hit = _sum_optional_field(covered, field)
            row[field] = total
            if field == "main_in":
                in_out_hits = n_hit
        row["in_out_coverage_rate"] = (
            round(in_out_hits / len(covered), 6) if covered else 0.0
        )
        attach_flow_direction(row)
        if row.get("flow_direction") != "unknown":
            direction_covered_concepts += 1
        if snapshot is not None:
            row["membership_snapshot_id"] = snapshot["snapshot_id"]
            row["membership_source_snapshot_at"] = snapshot["source_snapshot_at"]
        out.append(row)
    out.sort(key=lambda row: (
        row["net_inflow"] is not None,
        float(row["net_inflow"]) if row["net_inflow"] is not None else 0.0,
        row["concept_id"],
    ), reverse=True)
    meta = {
        "trade_date": _ymd(d8),
        "source": source_tag,
        "kind": kind_u,
        "layer": "L2" if kind_u == "GN" else "L1",
        "concept_count": len(out),
        "covered_concept_count": sum(row["covered_members"] > 0 for row in out),
        "direction_covered_concept_count": direction_covered_concepts,
        "in_out_coverage_rate": (
            round(direction_covered_concepts / len(out), 6) if out else 0.0
        ),
        "stock_rows": len(stock_by_code),
        "concept_db": str(path),
        "unit": "CNY",
        "membership_mode": "point_in_time" if point_in_time else "current",
        "membership_snapshot": snapshot,
        "direction_schema_version": DIRECTION_SCHEMA_VERSION,
        "multi_membership_overlap": True,
        "research_only": True,
        "ranking_integration": "disabled",
    }
    return out, meta


def narrow_concept_slice(
    items: Iterable[dict[str, Any]],
    *,
    min_members: int = 5,
    max_members: int = 400,
) -> list[dict[str, Any]]:
    """窄概念子集（供概练挂资金，不改名）。"""
    lo, hi = int(min_members), int(max_members)
    out = [
        dict(row)
        for row in items
        if lo <= int(row.get("member_count") or 0) <= hi
    ]
    out.sort(
        key=lambda row: (
            float(row.get("net_inflow") or 0),
            str(row.get("concept_id") or ""),
        ),
        reverse=True,
    )
    return out


def load_em_concept_snapshot(
    path: str | Path, trade_date: str
) -> list[dict[str, Any]]:
    """读取同日东财快照；日期不明或错位时拒绝用于对账。"""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StockDBFundFlowError(f"cannot read EM snapshot {source}: {exc}") from exc
    raw_date = payload.get("trade_date")
    if not raw_date:
        match = re.search(r"concept_(\d{8})", source.name)
        raw_date = match.group(1) if match else None
    if not raw_date or _d8(raw_date) != _d8(trade_date):
        raise StockDBFundFlowError(
            f"EM snapshot date {raw_date!r} does not match {_ymd(trade_date)}"
        )
    items = payload.get("items")
    if not isinstance(items, list):
        raise StockDBFundFlowError(f"EM snapshot has no items list: {source}")
    return [dict(item) for item in items if isinstance(item, dict)]


def _sign_agree(left: float, right: float) -> bool:
    if left == 0 or right == 0:
        return left == right
    return (left > 0) == (right > 0)


def _pearson(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 2:
        return None
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    numerator = sum((x - mx) * (y - my) for x, y in pairs)
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return round(numerator / (dx * dy), 6)


def compare_with_em(
    aggregated: Iterable[dict[str, Any]],
    em_rows: Iterable[dict[str, Any]],
    trade_date: str,
    *,
    alias_map: dict[str, str] | None = None,
    min_coverage: float = 0.8,
    min_matches: int = 20,
    min_name_match: float = 0.6,
    min_sign_agree: float = 0.65,
    min_pearson: float = 0.3,
    max_median_log10_ratio: float = 0.7,
) -> dict[str, Any]:
    """仅用明确名称/别名对账；模糊包含不会制造虚假匹配率。"""
    from quant.analysis.theme_alias import normalize_theme_label

    aggregated_list = list(aggregated)
    em_list = [row for row in em_rows if str(row.get("name") or "").strip()]
    em_by_norm: dict[str, dict[str, Any]] = {}
    em_raw_names: dict[str, str] = {}
    ambiguous: set[str] = set()
    exact_norms: set[str] = set()
    for row in em_list:
        raw_name = str(row["name"]).strip()
        norm = normalize_theme_label(raw_name, alias_map=alias_map)
        if not norm:
            continue
        if raw_name == norm:
            exact_norms.add(norm)
        if norm in em_by_norm:
            ambiguous.add(norm)
            # 规范名完全相同的记录优先于别名记录；不合并两个板块金额。
            if raw_name == norm and em_raw_names.get(norm) != norm:
                em_by_norm[norm] = row
                em_raw_names[norm] = raw_name
            continue
        em_by_norm[norm] = row
        em_raw_names[norm] = raw_name

    items: list[dict[str, Any]] = []
    matched_norms: set[str] = set()
    tdx_unmatched: list[str] = []
    for row in aggregated_list:
        name = str(row.get("name") or "").strip()
        norm = normalize_theme_label(name, alias_map=alias_map)
        em = em_by_norm.get(norm)
        if em is None:
            if name:
                tdx_unmatched.append(name)
            continue
        matched_norms.add(norm)
        em_net = _optional_finite(em.get("net_inflow"))
        em_super = _optional_finite(em.get("super_inflow"))
        em_big = _optional_finite(em.get("big_inflow"))
        em_large = (
            em_super + em_big
            if em_super is not None and em_big is not None else None
        )
        tdx_net = _optional_finite(row.get("net_inflow"))
        tdx_large = _optional_finite(row.get("large_force_inflow"))
        coverage = _optional_finite(row.get("coverage_rate")) or 0.0
        unresolved_alias = norm in ambiguous and norm not in exact_norms
        eligible = (
            coverage >= min_coverage and tdx_net is not None and em_net is not None
            and not unresolved_alias
        )
        item = {
            "concept_id": row.get("concept_id"),
            "name": name,
            "em_name": str(em.get("name") or ""),
            "normalized_name": norm,
            "coverage_rate": coverage,
            "eligible": eligible,
            "exclude_reason": "ambiguous_em_alias" if unresolved_alias else None,
            "alias_resolved_by_exact": norm in ambiguous and norm in exact_norms,
            "tdx_net_inflow": tdx_net,
            "em_net_inflow": em_net,
            "tdx_large_force_inflow": tdx_large,
            "em_large_force_inflow": em_large,
            "net_diff": (
                tdx_net - em_net
                if tdx_net is not None and em_net is not None else None
            ),
            "magnitude_ratio": (
                abs(tdx_net) / abs(em_net)
                if tdx_net is not None and em_net not in (None, 0) else None
            ),
        }
        items.append(item)

    eligible_items = [row for row in items if row["eligible"]]
    net_pairs = [
        (float(row["tdx_net_inflow"]), float(row["em_net_inflow"]))
        for row in eligible_items
    ]
    large_pairs = [
        (float(row["tdx_large_force_inflow"]), float(row["em_large_force_inflow"]))
        for row in eligible_items
        if row["tdx_large_force_inflow"] is not None
        and row["em_large_force_inflow"] is not None
    ]
    log_ratios = [
        math.log10(float(row["magnitude_ratio"]))
        for row in eligible_items
        if row["magnitude_ratio"] is not None and row["magnitude_ratio"] > 0
    ]
    em_count = len(em_list)
    matched_count = len(items)
    name_match_rate = matched_count / em_count if em_count else None
    tdx_count = sum(bool(str(row.get("name") or "").strip()) for row in aggregated_list)
    tdx_nonempty_count = sum(
        bool(str(row.get("name") or "").strip())
        and int(row.get("covered_members") or 0) > 0
        for row in aggregated_list
    )
    tdx_matched_nonempty_count = sum(
        int(row.get("covered_members") or 0) > 0
        and normalize_theme_label(
            str(row.get("name") or "").strip(), alias_map=alias_map
        ) in matched_norms
        for row in aggregated_list
    )
    tdx_name_match_rate = (
        tdx_matched_nonempty_count / tdx_nonempty_count
        if tdx_nonempty_count else None
    )
    sign_rate = (
        sum(_sign_agree(a, b) for a, b in net_pairs) / len(net_pairs)
        if net_pairs else None
    )
    large_sign_rate = (
        sum(_sign_agree(a, b) for a, b in large_pairs) / len(large_pairs)
        if large_pairs else None
    )
    pearson = _pearson(net_pairs)
    mean_coverage = (
        sum(float(row["coverage_rate"]) for row in eligible_items) / len(eligible_items)
        if eligible_items else None
    )
    median_log_ratio = median(log_ratios) if log_ratios else None
    thresholds = {
        "min_coverage": min_coverage,
        "min_matches": min_matches,
        "min_name_match": min_name_match,
        "min_sign_agree": min_sign_agree,
        "min_pearson": min_pearson,
        "max_median_log10_ratio": max_median_log10_ratio,
        "name_match_denominator": "tdx_nonempty_concepts",
        "unresolved_alias_policy": "exclude_from_metrics",
    }
    reasons: list[str] = []
    if len(eligible_items) < min_matches:
        reasons.append("insufficient_eligible_matches")
    if tdx_name_match_rate is None or tdx_name_match_rate < min_name_match:
        reasons.append("tdx_name_match_rate_below_threshold")
    if sign_rate is None or sign_rate < min_sign_agree:
        reasons.append("sign_agree_below_threshold")
    if pearson is None or pearson < min_pearson:
        reasons.append("pearson_below_threshold")
    if median_log_ratio is None or abs(median_log_ratio) > max_median_log10_ratio:
        reasons.append("amount_magnitude_out_of_range")
    metrics = {
        "em_count": em_count,
        "tdx_count": tdx_count,
        "tdx_nonempty_count": tdx_nonempty_count,
        "matched_count": matched_count,
        "tdx_matched_nonempty_count": tdx_matched_nonempty_count,
        "eligible_count": len(eligible_items),
        "name_match_rate": (
            round(name_match_rate, 6) if name_match_rate is not None else None
        ),
        "tdx_name_match_rate": (
            round(tdx_name_match_rate, 6) if tdx_name_match_rate is not None else None
        ),
        "excluded_ambiguous_count": sum(
            row["exclude_reason"] == "ambiguous_em_alias" for row in items
        ),
        "mean_coverage_rate": (
            round(mean_coverage, 6) if mean_coverage is not None else None
        ),
        "sign_agree_rate": round(sign_rate, 6) if sign_rate is not None else None,
        "large_force_sign_agree_rate": (
            round(large_sign_rate, 6) if large_sign_rate is not None else None
        ),
        "pearson": pearson,
        "median_magnitude_ratio": (
            round(10 ** median_log_ratio, 6) if median_log_ratio is not None else None
        ),
        "median_log10_magnitude_ratio": (
            round(median_log_ratio, 6) if median_log_ratio is not None else None
        ),
        "gate_passed": not reasons,
    }
    return {
        "trade_date": _ymd(trade_date),
        "comparison": "stockdb_tdx_concept_vs_em_concept",
        "metrics": metrics,
        "thresholds": thresholds,
        "gate_reasons": reasons,
        "ranking_integration": "disabled",
        "ambiguous_em_names": sorted(ambiguous),
        "ambiguous_matched_names": sorted(ambiguous & matched_norms),
        "unmatched_em_names": sorted(
            em_raw_names[norm] for norm in em_by_norm.keys() - matched_norms
        ),
        "unmatched_tdx_names": sorted(tdx_unmatched),
        "items": items,
    }


def summarize_reconcile_reports(
    reports: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """汇总多日对账；五日研究门禁与二十日影子评估严格分开。"""
    ordered = sorted(reports, key=lambda report: str(report.get("trade_date") or ""))
    if not ordered:
        raise StockDBFundFlowError("no reconcile reports supplied")
    dates = [str(report.get("trade_date") or "")[:10] for report in ordered]
    if any(not date for date in dates) or len(set(dates)) != len(dates):
        raise StockDBFundFlowError("report dates must be present and unique")
    day_rows: list[dict[str, Any]] = []
    for report, date in zip(ordered, dates, strict=True):
        metrics = report.get("metrics") or {}
        stock = report.get("stock_quality") or {}
        day_rows.append({
            "trade_date": date,
            "gate_passed": bool(metrics.get("gate_passed")),
            "normalized_stocks": int(stock.get("normalized_stocks") or 0),
            "stock_coverage_rate": stock.get("stock_coverage_rate"),
            "main_not_equal_xl_plus_l_count": int(
                stock.get("main_not_equal_xl_plus_l_count") or 0
            ),
            "eligible_count": int(metrics.get("eligible_count") or 0),
            "tdx_name_match_rate": metrics.get("tdx_name_match_rate"),
            "mean_coverage_rate": metrics.get("mean_coverage_rate"),
            "sign_agree_rate": metrics.get("sign_agree_rate"),
            "pearson": metrics.get("pearson"),
            "median_magnitude_ratio": metrics.get("median_magnitude_ratio"),
        })

    def stats(field: str) -> dict[str, float | None]:
        values = [
            number for row in day_rows
            if (number := _optional_finite(row.get(field))) is not None
        ]
        return {
            "min": round(min(values), 6) if values else None,
            "mean": round(sum(values) / len(values), 6) if values else None,
            "max": round(max(values), 6) if values else None,
        }

    gate_passed_days = sum(row["gate_passed"] for row in day_rows)
    all_days_passed = gate_passed_days == len(day_rows)
    return {
        "window": {"start": dates[0], "end": dates[-1]},
        "days": len(day_rows),
        "gate_passed_days": gate_passed_days,
        "all_days_gate_passed": all_days_passed,
        "five_day_research_gate_passed": len(day_rows) >= 5 and all_days_passed,
        "production_integration_allowed": False,
        "production_gate": "requires_20_trading_days_and_incremental_shadow_evaluation",
        "ranking_integration": "disabled",
        "metrics": {
            field: stats(field)
            for field in (
                "stock_coverage_rate", "eligible_count", "tdx_name_match_rate",
                "mean_coverage_rate", "sign_agree_rate", "pearson",
                "median_magnitude_ratio",
            )
        },
        "main_not_equal_xl_plus_l_total": sum(
            row["main_not_equal_xl_plus_l_count"] for row in day_rows
        ),
        "day_rows": day_rows,
    }


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """同一目录临时文件替换，避免任务中断留下半份 JSON。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


__all__ = [
    "AMOUNT_FIELDS",
    "DIRECTION_FIELDS",
    "DIRECTION_SCHEMA_VERSION",
    "FLOW_FIELDS",
    "SOURCE_STOCKDB",
    "SOURCE_TDX_AGG",
    "StockDBFundFlowError",
    "aggregate_tdx_concepts",
    "attach_flow_direction",
    "compare_with_em",
    "fetch_stockdb_moneyflow",
    "load_em_concept_snapshot",
    "narrow_concept_slice",
    "normalize_stockdb_rows",
    "summarize_reconcile_reports",
    "write_json_atomic",
]
