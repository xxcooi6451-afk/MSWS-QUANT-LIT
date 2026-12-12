"""Fixed-weight, next-day shadow evaluation for theme fund features.

This module is deliberately read-only with respect to production scoring. NumPy's
least-squares API is used for cross-sectional residualization:
https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
from scipy.stats import t as student_t

_MIN_SIGNIFICANCE_DAYS = 20
_CONFIDENCE_LEVEL = 0.95
_STABILITY_WINDOWS = 4


def _mean(values: Iterable[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def _ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        rank = (start + end - 1) / 2 + 1
        for position in range(start, end):
            ranks[ordered[position]] = rank
        start = end
    return ranks


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = _mean(left) or 0.0
    right_mean = _mean(right) or 0.0
    x = [value - left_mean for value in left]
    y = [value - right_mean for value in right]
    denominator = math.sqrt(
        sum(value * value for value in x) * sum(value * value for value in y)
    )
    if denominator <= 1e-15:
        return None
    return sum(a * b for a, b in zip(x, y, strict=True)) / denominator


def _spearman(left: list[float], right: list[float]) -> float | None:
    return _pearson(_ranks(left), _ranks(right))


def _residual(values: list[float], controls: list[list[float]]) -> list[float]:
    design = np.column_stack([np.ones(len(values)), *controls])
    coefficients = np.linalg.lstsq(design, np.asarray(values), rcond=None)[0]
    residual = np.asarray(values) - design @ coefficients
    return residual.tolist()


def _zscores(values: list[float]) -> list[float]:
    mean = _mean(values) or 0.0
    variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
    scale = math.sqrt(variance)
    if scale <= 1e-12:
        return [0.0] * len(values)
    return [(value - mean) / scale for value in values]


def _signed_log_amount(value: float) -> float:
    return math.copysign(math.log1p(abs(value) / 1e8), value)


def enrich_shadow_day(
    rows: list[dict[str, Any]], *, weight: float
) -> list[dict[str, Any]]:
    """Residualize fund flow against same-day return and concept size."""
    if not rows:
        return []
    pct = [float(row["em_pct"]) for row in rows]
    log_members = [math.log1p(float(row["member_count"])) for row in rows]
    flows = [_signed_log_amount(float(row["stockdb_net_inflow"])) for row in rows]
    fund_residual = _residual(flows, [pct, log_members])
    fund_z = _zscores(fund_residual)

    enriched = []
    for row, residual, zscore in zip(rows, fund_residual, fund_z, strict=True):
        item = dict(row)
        item["fund_residual"] = residual
        item["fund_z"] = zscore
        item["shadow_score"] = float(row["base_score"]) + float(weight) * zscore
        enriched.append(item)
    return enriched


def _top(
    rows: list[dict[str, Any]], score_key: str, top_n: int
) -> list[dict[str, Any]]:
    ordered = sorted(
        rows, key=lambda row: (-float(row[score_key]), str(row["name"]))
    )
    return ordered[:top_n]


def _top_return(rows: list[dict[str, Any]]) -> float | None:
    return _mean(float(row["next_pct"]) for row in rows)


def _top_hit_rate(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    return sum(float(row["next_pct"]) > 0 for row in rows) / len(rows)


def _turnover(previous: list[str], current: list[str]) -> float | None:
    if not previous or not current:
        return None
    return 1 - len(set(previous) & set(current)) / max(len(previous), len(current))


def _paired_significance(values: Iterable[float | None]) -> dict[str, Any]:
    valid = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    sample_days = len(valid)
    mean = _mean(valid)
    result: dict[str, Any] = {
        "status": "insufficient_sample",
        "test": "paired_student_t_two_sided",
        "sample_days": sample_days,
        "required_days": _MIN_SIGNIFICANCE_DAYS,
        "confidence_level": _CONFIDENCE_LEVEL,
        "mean": mean,
        "standard_error": None,
        "t_statistic": None,
        "p_value": None,
        "ci_lower": None,
        "ci_upper": None,
        "significant": None,
    }
    if sample_days < _MIN_SIGNIFICANCE_DAYS:
        return result

    variance = sum((value - float(mean)) ** 2 for value in valid) / (
        sample_days - 1
    )
    standard_error = math.sqrt(variance / sample_days)
    result["standard_error"] = standard_error
    if standard_error <= 1e-15:
        result["status"] = "zero_variance"
        return result

    t_statistic = float(mean) / standard_error
    degrees_of_freedom = sample_days - 1
    critical = float(
        student_t.ppf(1 - (1 - _CONFIDENCE_LEVEL) / 2, degrees_of_freedom)
    )
    margin = critical * standard_error
    result.update({
        "status": "estimated",
        "t_statistic": t_statistic,
        "p_value": float(
            2 * student_t.sf(abs(t_statistic), degrees_of_freedom)
        ),
        "ci_lower": float(mean) - margin,
        "ci_upper": float(mean) + margin,
        "significant": bool(float(mean) - margin > 0),
    })
    return result


def _window_stability(daily: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "insufficient_sample",
        "required_days": _MIN_SIGNIFICANCE_DAYS,
        "window_count": _STABILITY_WINDOWS,
        "windows": [],
        "positive_net_return_windows": 0,
        "positive_incremental_ic_windows": 0,
        "positive_net_return_window_share": None,
        "worst_net_return": None,
        "worst_incremental_ic": None,
        "stable": None,
    }
    if len(daily) < _MIN_SIGNIFICANCE_DAYS:
        return result

    base_size, larger_windows = divmod(len(daily), _STABILITY_WINDOWS)
    windows = []
    start = 0
    for index in range(_STABILITY_WINDOWS):
        size = base_size + int(index < larger_windows)
        rows = daily[start:start + size]
        start += size
        windows.append({
            "start_date": rows[0]["trade_date"],
            "end_date": rows[-1]["trade_date"],
            "sample_days": len(rows),
            "incremental_ic": _mean(row["incremental_ic"] for row in rows),
            "top_return_delta": _mean(row["top_return_delta"] for row in rows),
            "top_return_delta_net": _mean(
                row["top_return_delta_net"] for row in rows
            ),
        })

    positive_net = sum(
        (row["top_return_delta_net"] or 0) > 0 for row in windows
    )
    positive_ic = sum((row["incremental_ic"] or 0) > 0 for row in windows)
    net_values = [
        row["top_return_delta_net"]
        for row in windows
        if row["top_return_delta_net"] is not None
    ]
    ic_values = [
        row["incremental_ic"]
        for row in windows
        if row["incremental_ic"] is not None
    ]
    result.update({
        "status": "estimated",
        "windows": windows,
        "positive_net_return_windows": positive_net,
        "positive_incremental_ic_windows": positive_ic,
        "positive_net_return_window_share": positive_net / _STABILITY_WINDOWS,
        "worst_net_return": min(net_values) if net_values else None,
        "worst_incremental_ic": min(ic_values) if ic_values else None,
        "stable": bool(
            positive_net == _STABILITY_WINDOWS
            and positive_ic == _STABILITY_WINDOWS
        ),
    })
    return result


def evaluate_shadow(
    days: list[dict[str, Any]],
    *,
    weight: float = 2.0,
    top_n: int = 3,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Compare the existing score with a fixed StockDB residual overlay."""
    cost_bps = float(cost_bps)
    if not math.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be a finite non-negative number")
    daily = []
    baseline_sets: list[list[str]] = []
    shadow_sets: list[list[str]] = []

    for day in sorted(days, key=lambda value: str(value["trade_date"])):
        rows = enrich_shadow_day(list(day.get("items") or []), weight=weight)
        if not rows:
            continue
        flows = [float(row["stockdb_net_inflow"]) for row in rows]
        next_pct = [float(row["next_pct"]) for row in rows]
        base_score = [float(row["base_score"]) for row in rows]
        shadow_score = [float(row["shadow_score"]) for row in rows]
        pct = [float(row["em_pct"]) for row in rows]
        log_members = [math.log1p(float(row["member_count"])) for row in rows]
        label_residual = _residual(next_pct, [pct, log_members])

        baseline_top = _top(rows, "base_score", top_n)
        shadow_top = _top(rows, "shadow_score", top_n)
        baseline_names = [str(row["name"]) for row in baseline_top]
        shadow_names = [str(row["name"]) for row in shadow_top]
        baseline_sets.append(baseline_names)
        shadow_sets.append(shadow_names)
        baseline_ic = _spearman(base_score, next_pct)
        shadow_ic = _spearman(shadow_score, next_pct)
        baseline_return = _top_return(baseline_top)
        shadow_return = _top_return(shadow_top)
        daily.append({
            "trade_date": day["trade_date"],
            "next_date": day["next_date"],
            "sample_count": len(rows),
            "raw_fund_ic": _spearman(flows, next_pct),
            "residual_ic": _spearman(
                [float(row["fund_residual"]) for row in rows], label_residual
            ),
            "fund_direction_hit_rate": _mean(
                float(math.copysign(1, flow) == math.copysign(1, value))
                for flow, value in zip(flows, next_pct, strict=True)
            ),
            "baseline_ic": baseline_ic,
            "shadow_ic": shadow_ic,
            "incremental_ic": (
                shadow_ic - baseline_ic
                if shadow_ic is not None and baseline_ic is not None
                else None
            ),
            "baseline_top_names": baseline_names,
            "shadow_top_names": shadow_names,
            "baseline_top_return": baseline_return,
            "shadow_top_return": shadow_return,
            "top_return_delta": (
                shadow_return - baseline_return
                if shadow_return is not None and baseline_return is not None
                else None
            ),
            "baseline_top_hit_rate": _top_hit_rate(baseline_top),
            "shadow_top_hit_rate": _top_hit_rate(shadow_top),
        })

    cost_rate_pct = cost_bps / 100.0
    for index, row in enumerate(daily):
        if index == 0:
            baseline_day_turnover = float(bool(baseline_sets[index]))
            shadow_day_turnover = float(bool(shadow_sets[index]))
        else:
            baseline_day_turnover = _turnover(
                baseline_sets[index - 1], baseline_sets[index]
            )
            shadow_day_turnover = _turnover(
                shadow_sets[index - 1], shadow_sets[index]
            )
        baseline_cost = (
            baseline_day_turnover * cost_rate_pct
            if baseline_day_turnover is not None
            else None
        )
        shadow_cost = (
            shadow_day_turnover * cost_rate_pct
            if shadow_day_turnover is not None
            else None
        )
        baseline_net = (
            row["baseline_top_return"] - baseline_cost
            if row["baseline_top_return"] is not None and baseline_cost is not None
            else None
        )
        shadow_net = (
            row["shadow_top_return"] - shadow_cost
            if row["shadow_top_return"] is not None and shadow_cost is not None
            else None
        )
        row.update({
            "baseline_top_turnover": baseline_day_turnover,
            "shadow_top_turnover": shadow_day_turnover,
            "baseline_cost_pct": baseline_cost,
            "shadow_cost_pct": shadow_cost,
            "baseline_top_return_net": baseline_net,
            "shadow_top_return_net": shadow_net,
            "top_return_delta_net": (
                shadow_net - baseline_net
                if shadow_net is not None and baseline_net is not None
                else None
            ),
        })

    baseline_turnover = [
        _turnover(previous, current)
        for previous, current in zip(
            baseline_sets, baseline_sets[1:], strict=False
        )
    ]
    shadow_turnover = [
        _turnover(previous, current)
        for previous, current in zip(shadow_sets, shadow_sets[1:], strict=False)
    ]
    summary = {
        "evaluated_days": len(daily),
        "raw_fund_ic": _mean(row["raw_fund_ic"] for row in daily),
        "residual_ic": _mean(row["residual_ic"] for row in daily),
        "fund_direction_hit_rate": _mean(
            row["fund_direction_hit_rate"] for row in daily
        ),
        "baseline_ic": _mean(row["baseline_ic"] for row in daily),
        "shadow_ic": _mean(row["shadow_ic"] for row in daily),
        "incremental_ic": _mean(row["incremental_ic"] for row in daily),
        "baseline_top_return": _mean(row["baseline_top_return"] for row in daily),
        "shadow_top_return": _mean(row["shadow_top_return"] for row in daily),
        "top_return_delta": _mean(row["top_return_delta"] for row in daily),
        "baseline_top_hit_rate": _mean(row["baseline_top_hit_rate"] for row in daily),
        "shadow_top_hit_rate": _mean(row["shadow_top_hit_rate"] for row in daily),
        "baseline_top_turnover": _mean(baseline_turnover),
        "shadow_top_turnover": _mean(shadow_turnover),
        "top_return_win_days": sum(
            (row["top_return_delta"] or 0) > 0 for row in daily
        ),
    }
    summary["top_hit_delta"] = (
        summary["shadow_top_hit_rate"] - summary["baseline_top_hit_rate"]
        if summary["shadow_top_hit_rate"] is not None
        and summary["baseline_top_hit_rate"] is not None
        else None
    )
    summary["top_turnover_delta"] = (
        summary["shadow_top_turnover"] - summary["baseline_top_turnover"]
        if summary["shadow_top_turnover"] is not None
        and summary["baseline_top_turnover"] is not None
        else None
    )
    net_top_return_delta = _mean(row["top_return_delta_net"] for row in daily)
    cost_diagnostics = {
        "one_way_cost_bps": cost_bps,
        "return_unit": "percentage_points",
        "turnover_definition": "one_way_names_changed_including_initial_purchase",
        "baseline_top_return_net": _mean(
            row["baseline_top_return_net"] for row in daily
        ),
        "shadow_top_return_net": _mean(
            row["shadow_top_return_net"] for row in daily
        ),
        "top_return_delta_net": net_top_return_delta,
        "incremental_cost_drag": (
            summary["top_return_delta"] - net_top_return_delta
            if summary["top_return_delta"] is not None
            and net_top_return_delta is not None
            else None
        ),
    }
    diagnostics = {
        "significance": {
            "top_return_delta": _paired_significance(
                row["top_return_delta"] for row in daily
            ),
            "incremental_ic": _paired_significance(
                row["incremental_ic"] for row in daily
            ),
            "top_return_delta_net": _paired_significance(
                row["top_return_delta_net"] for row in daily
            ),
        },
        "stability": _window_stability(daily),
        "cost": cost_diagnostics,
    }

    if len(daily) < 20:
        gate = {"pass": False, "reason": "requires_at_least_20_paired_days"}
    elif all(
        (summary[key] or 0) > 0
        for key in (
            "residual_ic",
            "incremental_ic",
            "top_return_delta",
            "top_hit_delta",
        )
    ) and (summary["top_turnover_delta"] or 0) <= 0.05:
        if net_top_return_delta is None or net_top_return_delta <= 0:
            gate = {"pass": False, "reason": "cost_adjusted_increment_not_positive"}
        elif diagnostics["significance"]["top_return_delta_net"][
            "significant"
        ] is not True:
            gate = {
                "pass": False,
                "reason": "net_increment_not_statistically_significant",
            }
        elif diagnostics["stability"]["stable"] is not True:
            gate = {
                "pass": False,
                "reason": "cross_window_stability_not_established",
            }
        else:
            gate = {
                "pass": True,
                "reason": "positive_significant_stable_net_increment",
            }
    else:
        gate = {"pass": False, "reason": "incremental_effect_not_established"}
    return {
        "method": {
            "fund_transform": "signed_log1p_cny_1e8",
            "controls": ["same_day_em_pct", "log1p_member_count"],
            "weight": float(weight),
            "top_n": int(top_n),
            "one_way_cost_bps": cost_bps,
            "return_unit": "percentage_points",
            "significance_min_days": _MIN_SIGNIFICANCE_DAYS,
            "confidence_level": _CONFIDENCE_LEVEL,
            "stability_windows": _STABILITY_WINDOWS,
            "label": "next_trading_day_em_concept_pct",
        },
        "summary": summary,
        "daily": daily,
        "diagnostics": diagnostics,
        "gate": gate,
        "ranking_integration": "disabled",
    }
