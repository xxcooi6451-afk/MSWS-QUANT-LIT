"""失效/错误归因：不能仅用次日涨跌定义成败。"""
from __future__ import annotations

from typing import Any

ATTRIBUTION_CODES = (
    "THEME_DIRECTION_ERROR",
    "THEME_TIMING_ERROR",
    "STOCK_SELECTION_ERROR",
    "STRUCTURE_IDENTIFICATION_ERROR",
    "MARKET_REGIME_CHANGE",
    "DATA_QUALITY_ERROR",
    "RULE_DESIGN_ERROR",
    "EXECUTION_CONDITION_ERROR",
)


def attribute_verification(
    verification: dict[str, Any],
    *,
    asof_quality: dict[str, Any] | None = None,
    market_asof: dict[str, Any] | None = None,
    market_future: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """根据多周期验证结果生成归因列表。"""
    results = list(verification.get("results") or [])
    attrs = _quality_attributions(asof_quality or {})
    attrs.extend(_market_attributions(market_asof, market_future))
    attrs.extend(_theme_attributions(results))
    attrs.extend(_mainline_attributions(results))
    attrs.extend(_stock_attributions(results))
    uniq = _deduplicate(attrs)

    return {
        "asof": verification.get("asof"),
        "run_id": verification.get("run_id"),
        "theme_id": verification.get("theme_id"),
        "attributions": list(uniq.values()),
        "n": len(uniq),
        "rule_version": "attribution-p3-2026.12",
    }


def _quality_attributions(quality: dict[str, Any]) -> list[dict[str, Any]]:
    if str(quality.get("status") or "").upper() == "FAIL":
        return [
            _attr(
                "DATA_QUALITY_ERROR",
                "asof 数据质量 FAIL，验证结论不可作为规则优劣依据",
                evidence=["quality=FAIL"],
            )
        ]
    return []


def _market_attributions(
    market_asof: dict[str, Any] | None,
    market_future: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    m0 = str((market_asof or {}).get("market_state") or "")
    m1 = str((market_future or {}).get("market_state") or "")
    if m0 and m1 and m0 != m1 and m1 in ("RETREAT", "CHAOTIC") and m0 in (
        "EXPANSION",
        "IGNITION",
        "OVERHEATED",
    ):
        return [
            _attr(
                "MARKET_REGIME_CHANGE",
                f"市场环境切换 {m0}→{m1}",
                evidence=[f"regime:{m0}->{m1}"],
            )
        ]
    return []


def _failed_results(
    results: list[dict[str, Any]], target: str
) -> list[dict[str, Any]]:
    return [
        r
        for r in results
        if r.get("target") == target
        and r.get("status") == "DONE"
        and not r.get("passed")
    ]


def _checks(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        c["name"]: c for c in (result.get("checks") or []) if c.get("name")
    }


def _check_failed(checks: dict[str, dict[str, Any]], name: str) -> bool:
    return bool(checks.get(name) and not checks[name].get("pass"))


def _theme_attributions(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attrs = []
    for result in _failed_results(results, "THEME_JUDGEMENT"):
        checks = _checks(result)
        if _check_failed(checks, "heat_persistence"):
            attrs.append(
                _attr(
                    "THEME_DIRECTION_ERROR",
                    f"H{result.get('horizon')} 热度未能维持",
                    evidence=[
                        f"horizon={result.get('horizon')}",
                        "heat_persistence",
                    ],
                    horizon=result.get("horizon"),
                )
            )
        life = checks.get("lifecycle_reasonable")
        if life and not life.get("pass"):
            attrs.append(
                _attr(
                    "THEME_TIMING_ERROR",
                    f"H{result.get('horizon')} 生命周期判断不合理（可能过早退潮）",
                    evidence=[
                        f"lifecycle asof={life.get('asof')} "
                        f"future={life.get('future')}"
                    ],
                    horizon=result.get("horizon"),
                )
            )
    return attrs


def _mainline_attributions(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attrs = []
    for result in _failed_results(results, "MAINLINE_JUDGEMENT"):
        checks = _checks(result)
        if _check_failed(checks, "not_premature"):
            attrs.append(
                _attr(
                    "THEME_TIMING_ERROR",
                    "主线确认过早",
                    evidence=[f"asof_level={result.get('asof_level')}"],
                    horizon=result.get("horizon"),
                )
            )
        if _check_failed(checks, "not_too_late"):
            attrs.append(
                _attr(
                    "THEME_TIMING_ERROR",
                    "主线确认过晚",
                    evidence=[f"asof_level={result.get('asof_level')}"],
                    horizon=result.get("horizon"),
                )
            )
        if _check_failed(checks, "strengthen_supported"):
            attrs.append(
                _attr(
                    "RULE_DESIGN_ERROR",
                    "强化规则未获后续支持，需复审阈值",
                    evidence=["strengthen_supported=false"],
                    horizon=result.get("horizon"),
                )
            )
    return attrs


def _stock_selection_attribution(
    result: dict[str, Any], checks: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    stock_code = result.get("stock_code")
    horizon = result.get("horizon")
    if _check_failed(checks, "invalidation_not_triggered"):
        return _attr(
            "EXECUTION_CONDITION_ERROR",
            f"候选 {stock_code} 触发失效条件",
            evidence=[f"candidate_id={result.get('candidate_id')}"],
            horizon=horizon,
            stock_code=stock_code,
        )
    if _check_failed(checks, "relative_strength"):
        return _attr(
            "STOCK_SELECTION_ERROR",
            f"候选 {stock_code} 相对强度未能延续",
            evidence=[f"candidate_id={result.get('candidate_id')}"],
            horizon=horizon,
            stock_code=stock_code,
        )
    return _attr(
        "STOCK_SELECTION_ERROR",
        f"候选 {stock_code} 多周期验证未通过",
        evidence=[f"score={result.get('score')}"],
        horizon=horizon,
        stock_code=stock_code,
    )


def _stock_attributions(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attrs = []
    for result in _failed_results(results, "STOCK_CANDIDATE"):
        attrs.append(_stock_selection_attribution(result, _checks(result)))

        # 结构角色相关失败信号
        if result.get("candidate_status_eval") == "INVALIDATED":
            attrs.append(
                _attr(
                    "STRUCTURE_IDENTIFICATION_ERROR",
                    f"结构失效 {result.get('stock_code')}",
                    evidence=["structure_break/invalidated"],
                    horizon=result.get("horizon"),
                    stock_code=result.get("stock_code"),
                )
            )
    return attrs


def _deduplicate(attrs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    # 去重：同 code+horizon+message
    uniq: dict[str, dict[str, Any]] = {}
    for attr in attrs:
        key = (
            f"{attr['code']}|{attr.get('horizon')}|"
            f"{attr.get('stock_code')}|{attr['message']}"
        )
        uniq[key] = attr
    return uniq


def _attr(
    code: str,
    message: str,
    *,
    evidence: list[str] | None = None,
    horizon: int | None = None,
    stock_code: str | None = None,
) -> dict[str, Any]:
    if code not in ATTRIBUTION_CODES:
        code = "RULE_DESIGN_ERROR"
    return {
        "code": code,
        "message": message,
        "evidence": list(evidence or []),
        "horizon": horizon,
        "stock_code": stock_code,
    }
