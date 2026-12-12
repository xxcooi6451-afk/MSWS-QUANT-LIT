"""主模型 + 交叉验证（C9-5）：禁止多模型简单平均。"""
from __future__ import annotations

from typing import Any

# 主模型候选优先级（仅 PASS 且非 PROXY 可当主模型）
_PRIMARY_ORDER = ("PE", "CYCLE_PE", "PB")
_CROSS_KEYS = (
    "PB",
    "DIVIDEND_A",
    "DIVIDEND_B",
    "DIVIDEND_YIELD",
    "DCF_FORMAL",
    "EV_EBITDA",
    "SOTP",
    "DCF",
    "CYCLE_PE",
    "PE",
)


def _equity(model: dict[str, Any] | None) -> float | None:
    if not model:
        return None
    v = model.get("equity_value")
    if v is None:
        base = (model.get("scenarios") or {}).get("base") or {}
        v = base.get("equity_value")
    try:
        if v is None:
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _is_formal_pass(key: str, model: dict[str, Any]) -> bool:
    if not model:
        return False
    code = str(model.get("model_code") or key)
    if code == "PROFIT_CAP_PROXY":
        return False
    if model.get("status") != "PASS":
        return False
    # C9-2 / C15：未校准不得作主模型
    if model.get("review_required") or model.get("review_flag") == "REVIEW_REQUIRED":
        return False
    if str(model.get("calibration_status") or "") == "uncalibrated":
        return False
    return str(model.get("applicability") or "").upper() != "C"


def _label(key: str, model: dict[str, Any]) -> str:
    return str(model.get("model_code") or key)


def select_primary_model(
    valuations: dict[str, Any],
    company_type: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按优先级选主模型；不适用时标明原因。"""
    ctype = company_type or {}
    preferred = list(ctype.get("applicable_models") or [])
    # 画像优先：若 applicable 含 PE/CYCLE_PE/PB，先试这些
    order = []
    for k in preferred:
        ku = str(k).upper().replace("-", "_")
        if ku in ("PE", "CYCLE_PE", "PB") and ku not in order:
            order.append(ku)
    for k in _PRIMARY_ORDER:
        if k not in order:
            order.append(k)

    for key in order:
        model = valuations.get(key) or {}
        if _is_formal_pass(key, model):
            return {
                "key": key,
                "model_code": _label(key, model),
                "status": "PASS",
                "equity_value": _equity(model),
                "role": "primary",
                "selection_rule": f"priority={order}",
            }

    return {
        "key": None,
        "model_code": None,
        "status": "N/A",
        "equity_value": None,
        "role": "primary",
        "selection_rule": f"priority={order}",
        "reason": "无正式 PASS 模型可作主估值（PROXY 不可升格）",
    }


def _diff_note(primary_ev: float | None, other_ev: float | None) -> str:
    if primary_ev is None or other_ev is None or primary_ev == 0:
        return "无法量化差异（缺主值或交叉值）"
    ratio = other_ev / primary_ev - 1.0
    pct = f"{ratio * 100:+.1f}%"
    if abs(ratio) < 0.1:
        band = "大致一致"
    elif abs(ratio) < 0.25:
        band = "中等偏离"
    else:
        band = "显著偏离"
    return f"相对主模型 {pct}（{band}）"


def build_cross_validation(
    valuations: dict[str, Any],
    company_type: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """产出主模型 + 交叉项 + 差异解释；明确不做平均。"""
    primary = select_primary_model(valuations, company_type)
    primary_ev = primary.get("equity_value")
    primary_key = primary.get("key")

    crosses: list[dict[str, Any]] = []
    seen: set[str] = set()
    for key in _CROSS_KEYS:
        if key == primary_key or key in seen:
            continue
        seen.add(key)
        model = valuations.get(key) or {}
        if not model:
            continue
        status = model.get("status")
        code = _label(key, model)
        if key == "DCF" and code == "DCF":
            code = "PROFIT_CAP_PROXY"
        role = "proxy_cross" if (
            status == "PROXY" or code == "PROFIT_CAP_PROXY"
        ) else "cross"
        ev = _equity(model)
        entry = {
            "key": key,
            "model_code": code,
            "status": status,
            "role": role,
            "equity_value": ev,
            "applicability": model.get("applicability"),
            "diff_vs_primary": _diff_note(primary_ev, ev)
            if status in ("PASS", "PROXY")
            else None,
            "note": model.get("note") or model.get("reason") or "",
        }
        crosses.append(entry)

    explanations: list[str] = []
    if primary.get("status") != "PASS":
        explanations.append(primary.get("reason") or "主模型缺失")
    else:
        explanations.append(
            f"主模型={primary.get('model_code')}，"
            f"股权价值={primary_ev}；交叉项仅作校验，不与主值平均。"
        )
        explanations.extend(
            f"{c['model_code']}({c['status']}): {c['diff_vs_primary']}"
            + (f"；{c['note']}" if c.get("note") else "")
            for c in crosses
            if c.get("diff_vs_primary")
        )

    return {
        "policy": "NO_SIMPLE_AVERAGE",
        "no_simple_average": True,
        "primary": primary,
        "cross_checks": crosses,
        "explanations": explanations,
        "blended_equity_value": None,  # 显式拒绝合成均价
        "note": "禁止多模型简单平均；报告只展示主模型结论 + 交叉差异解释",
    }
