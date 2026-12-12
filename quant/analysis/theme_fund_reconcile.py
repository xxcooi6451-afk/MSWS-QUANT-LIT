"""Tushare 概念聚合资金与东财概念资金的只读对账。

名称匹配独立于展示层别名：默认只允许去「概念」后缀及明确的资金对账别名，
不使用 substring，也不把宽泛的展示别名直接当作同一资金板块。
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from statistics import median
from typing import Any

from quant.analysis.tushare_fund_flow import FLOW_FIELDS, _ymd

DEFAULT_RECONCILE_ALIASES = {
    "人工智能": "AI应用",
}


def _optional_finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _normalize_name(name: str, alias_map: dict[str, str] | None) -> str:
    aliases = DEFAULT_RECONCILE_ALIASES if alias_map is None else alias_map
    label = str(name or "").strip().lstrip("*")
    if not label:
        return ""
    if label in aliases:
        return str(aliases[label]).strip()
    bare = label.removesuffix("概念")
    return str(aliases.get(bare, bare)).strip()


def _name_index(
    rows: Iterable[dict[str, Any]], alias_map: dict[str, str] | None
) -> tuple[dict[str, list[tuple[str, dict[str, Any]]]], int]:
    index: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    count = 0
    for row in rows:
        raw_name = str(row.get("name") or "").strip()
        if not raw_name:
            continue
        normalized = _normalize_name(raw_name, alias_map)
        if not normalized:
            continue
        index.setdefault(normalized, []).append((raw_name, row))
        count += 1
    return index, count


def _sign_agree(left: float, right: float) -> bool:
    if left == 0 or right == 0:
        return left == right
    return (left > 0) == (right > 0)


def _pearson(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 2:
        return None
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    denominator_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
    denominator_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
    if denominator_x <= 1e-12 or denominator_y <= 1e-12:
        return None
    return round(numerator / (denominator_x * denominator_y), 6)


def _field_metrics(
    matches: list[dict[str, Any]], field: str
) -> dict[str, Any]:
    pairs = [
        (row["tdx"][field], row["em"][field])
        for row in matches
        if row["tdx"][field] is not None and row["em"][field] is not None
    ]
    ratios = [abs(left) / abs(right) for left, right in pairs if right != 0]
    sign_rate = (
        sum(_sign_agree(left, right) for left, right in pairs) / len(pairs)
        if pairs else None
    )
    # 方向一致率使用全部成对样本；相关性只衡量同方向样本的规模同步性。
    magnitude_pairs = [
        (abs(left), abs(right)) for left, right in pairs
        if _sign_agree(left, right)
    ]
    return {
        "n_compare": len(pairs),
        "sign_agree_rate": round(sign_rate, 6) if sign_rate is not None else None,
        "pearson": _pearson(magnitude_pairs),
        "median_abs_amount_ratio": (
            round(median(ratios), 6) if ratios else None
        ),
    }


def reconcile_theme_moneyflow(
    tdx_rows: Iterable[dict[str, Any]],
    em_rows: Iterable[dict[str, Any]],
    *,
    trade_date: str | None = None,
    alias_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """生成逐字段对账报告；缺失金额不参与比较，更不会按零处理。"""
    tdx_index, n_tdx = _name_index(tdx_rows, alias_map)
    em_index, n_em = _name_index(em_rows, alias_map)
    matches: list[dict[str, Any]] = []
    matched_norms: set[str] = set()
    coverage_values: list[float] = []

    for normalized, left_candidates in tdx_index.items():
        right_candidates = em_index.get(normalized, [])
        # 同一规范名有多条记录时不猜测应该匹配哪一条。
        if len(left_candidates) != 1 or len(right_candidates) != 1:
            continue
        tdx_name, tdx = left_candidates[0]
        em_name, em = right_candidates[0]
        tdx_values = {field: _optional_finite(tdx.get(field)) for field in FLOW_FIELDS}
        em_values = {field: _optional_finite(em.get(field)) for field in FLOW_FIELDS}
        coverage = _optional_finite(tdx.get("coverage"))
        if coverage is not None and 0.0 <= coverage <= 1.0:
            coverage_values.append(coverage)
        else:
            coverage = None
        matches.append({
            "name": tdx_name,
            "em_name": em_name,
            "normalized_name": normalized,
            "coverage": coverage,
            "tdx": tdx_values,
            "em": em_values,
        })
        matched_norms.add(normalized)

    metrics = {field: _field_metrics(matches, field) for field in FLOW_FIELDS}
    unmatched_tdx = sorted(
        raw_name
        for normalized, candidates in tdx_index.items()
        if normalized not in matched_norms
        for raw_name, _ in candidates
    )
    unmatched_em = sorted(
        raw_name
        for normalized, candidates in em_index.items()
        if normalized not in matched_norms
        for raw_name, _ in candidates
    )
    denominator = max(n_tdx, n_em)
    report: dict[str, Any] = {
        "trade_date": _ymd(trade_date) if trade_date else None,
        "comparison": "tushare_tdx_concept_vs_em_concept",
        "counts": {
            "n_tdx": n_tdx,
            "n_em": n_em,
            "n_matched": len(matches),
            "n_compare": metrics["net_inflow"]["n_compare"],
        },
        "name_match_rate": len(matches) / denominator if denominator else None,
        "coverage": {
            "median": median(coverage_values) if coverage_values else None,
            "mean": (
                sum(coverage_values) / len(coverage_values)
                if coverage_values else None
            ),
            "min": min(coverage_values) if coverage_values else None,
            "n": len(coverage_values),
        },
        "metrics": metrics,
        "unmatched_tdx": unmatched_tdx,
        "unmatched_em": unmatched_em,
        "items": matches,
        "ranking_integration": {
            "enabled": False,
            "mode": "observation_only",
            "reason": "对账通过也不证明资金因子具有增量收益",
        },
    }
    report["quality_gate"] = evaluate_quality_gate(report)
    return report


def evaluate_quality_gate(
    report: dict[str, Any],
    *,
    min_samples: int = 20,
    min_name_match: float = 0.6,
    min_coverage: float = 0.8,
    min_sign_agree: float = 0.65,
    min_pearson: float = 0.3,
    max_median_log10_ratio: float = 0.7,
) -> dict[str, Any]:
    """评估研究数据质量；无论结果如何都不授权评分或排名接入。"""
    net = (report.get("metrics") or {}).get("net_inflow") or {}
    ratio = _optional_finite(net.get("median_abs_amount_ratio"))
    values = {
        "sample_count": (report.get("counts") or {}).get("n_compare"),
        "name_match_rate": report.get("name_match_rate"),
        "median_coverage": (report.get("coverage") or {}).get("median"),
        "net_sign_agreement": net.get("sign_agree_rate"),
        "net_pearson": net.get("pearson"),
        "net_amount_ratio": ratio,
    }
    thresholds = {
        "sample_count": min_samples,
        "name_match_rate": min_name_match,
        "median_coverage": min_coverage,
        "net_sign_agreement": min_sign_agree,
        "net_pearson": min_pearson,
        "net_amount_ratio": max_median_log10_ratio,
    }
    numeric = {
        name: _optional_finite(value) for name, value in values.items()
    }
    passed = {
        "sample_count": (
            numeric["sample_count"] is not None
            and numeric["sample_count"] >= min_samples
        ),
        "name_match_rate": (
            numeric["name_match_rate"] is not None
            and numeric["name_match_rate"] >= min_name_match
        ),
        "median_coverage": (
            numeric["median_coverage"] is not None
            and numeric["median_coverage"] >= min_coverage
        ),
        "net_sign_agreement": (
            numeric["net_sign_agreement"] is not None
            and numeric["net_sign_agreement"] >= min_sign_agree
        ),
        "net_pearson": (
            numeric["net_pearson"] is not None
            and numeric["net_pearson"] >= min_pearson
        ),
        "net_amount_ratio": (
            ratio is not None and ratio > 0
            and abs(math.log10(ratio)) <= max_median_log10_ratio
        ),
    }
    checks = [
        {
            "name": name,
            "passed": passed[name],
            "value": values[name],
            "threshold": thresholds[name],
        }
        for name in thresholds
    ]
    return {
        "passed": all(passed.values()),
        "mode": "observation_only",
        "checks": checks,
        "ranking_integration_enabled": False,
    }


__all__ = [
    "DEFAULT_RECONCILE_ALIASES",
    "evaluate_quality_gate",
    "reconcile_theme_moneyflow",
]
