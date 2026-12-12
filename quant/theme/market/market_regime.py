"""市场环境识别（P1）：规则可配置，不单靠一个指标。

状态：CHAOTIC / IGNITION / EXPANSION / OVERHEATED / RETREAT
"""
from __future__ import annotations

from typing import Any

STATES = (
    "CHAOTIC",
    "IGNITION",
    "EXPANSION",
    "OVERHEATED",
    "RETREAT",
)

STATE_ZH = {
    "CHAOTIC": "混沌期",
    "IGNITION": "启动期",
    "EXPANSION": "扩张期",
    "OVERHEATED": "过热期",
    "RETREAT": "退潮期",
}

# 可配置阈值（非最优实盘参数；待验证）
DEFAULT_THRESHOLDS: dict[str, float] = {
    "zt_weak": 30.0,
    "zt_ok": 50.0,
    "zt_hot": 80.0,
    "max_lbts_space": 5.0,
    "max_lbts_hot": 7.0,
    "break_elevated": 0.35,
    "break_high": 0.50,
    "promote_ok": 0.25,
    "promote_strong": 0.40,
    "active_themes_ok": 8.0,
}


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _regime_evidence(
    zt: int,
    dt: int,
    peak: int,
    break_rate: float | None,
    break_count: float,
    promote_rate: float | None,
    themes: int,
) -> list[str]:
    evidence = [f"涨停={zt}"]
    if dt:
        evidence.append(f"跌停={dt}")
    evidence.append(f"最高连板={peak}")
    if break_rate is not None:
        evidence.append(f"炸板率={break_rate:.0%}（炸板数={break_count:.0f}）")
    if promote_rate is not None:
        evidence.append(f"晋级率={float(promote_rate):.0%}")
    evidence.append(f"活跃题材数={themes}")
    return evidence


def _regime_flags(
    zt: int,
    peak: int,
    themes: int,
    break_rate: float | None,
    promote_rate: float | None,
    thresholds: dict[str, float],
) -> dict[str, bool]:
    return {
        "hot_height": peak >= thresholds["max_lbts_hot"],
        "space_ok": peak >= thresholds["max_lbts_space"],
        "zt_hot": zt >= thresholds["zt_hot"],
        "zt_ok": zt >= thresholds["zt_ok"],
        "zt_weak": zt < thresholds["zt_weak"],
        "br_high": break_rate is not None and break_rate >= thresholds["break_high"],
        "br_elev": break_rate is not None and break_rate >= thresholds["break_elevated"],
        "promo_strong": promote_rate is not None and float(promote_rate) >= thresholds["promote_strong"],
        "promo_ok": promote_rate is None or float(promote_rate) >= thresholds["promote_ok"],
        "themes_ok": themes >= thresholds["active_themes_ok"],
    }


def _weak_regime(
    previous_state: str | None, flags: dict[str, bool]
) -> tuple[str, float, list[str], list[str], list[str]]:
    state = (
        "RETREAT"
        if previous_state in ("OVERHEATED", "EXPANSION", "RETREAT") or flags["br_high"]
        else "CHAOTIC"
    )
    confidence = 0.55 if state == "RETREAT" else 0.5
    if state == "RETREAT":
        evidence = ["涨停偏弱且高度/扩散不足 → 退潮倾向"]
    else:
        evidence = ["活跃度低、主线未稳 → 混沌"]
    risks = ["HIGH_BREAK_RATE"] if flags["br_high"] else []
    return state, confidence, evidence, risks, []


def _is_overheated(
    peak: int, flags: dict[str, bool], thresholds: dict[str, float]
) -> bool:
    return (flags["hot_height"] and flags["zt_hot"]) or (
        peak >= thresholds["max_lbts_hot"] and flags["zt_ok"] and flags["br_elev"]
    )


def _select_regime(
    zt: int,
    peak: int,
    themes: int,
    previous_state: str | None,
    flags: dict[str, bool],
    thresholds: dict[str, float],
) -> tuple[str, float, list[str], list[str], list[str]]:
    evidence: list[str] = []
    risks: list[str] = []
    contradicting: list[str] = []
    if flags["zt_weak"] and peak <= 3 and (flags["br_elev"] or themes < 5):
        return _weak_regime(previous_state, flags)
    if _is_overheated(peak, flags, thresholds):
        state, confidence = "OVERHEATED", 0.6
        evidence.append("高度与涨停量同时偏高 → 过热风险")
        risks.append("CROWDED_HEIGHT")
        if flags["br_high"]:
            risks.append("HIGH_BREAK_RATE")
            contradicting.append("炸板率高，过热可能转向退潮")
    elif (
        flags["zt_ok"]
        and flags["space_ok"]
        and flags["themes_ok"]
        and flags["promo_ok"]
        and not flags["br_high"]
    ):
        state = "EXPANSION"
        confidence = 0.62 if flags["promo_strong"] else 0.55
        evidence.append("涨停广度+高度+题材扩散同步 → 扩张")
    elif (zt >= thresholds["zt_weak"] and (flags["space_ok"] or flags["themes_ok"])) and not flags["br_high"]:
        state, confidence = "IGNITION", 0.52
        evidence.append("活跃度改善、有效高度/题材出现 → 启动")
    else:
        state, confidence = "CHAOTIC", 0.48
        evidence.append("指标未形成稳定组合 → 混沌")
    return state, confidence, evidence, risks, contradicting


def classify_market_regime(
    *,
    zt_count: int = 0,
    dt_count: int = 0,
    break_count: int | float = 0,
    max_lbts: int = 0,
    promote_rate: float | None = None,
    active_theme_n: int = 0,
    previous_state: str | None = None,
    thresholds: dict[str, float] | None = None,
    asof: str | None = None,
) -> dict[str, Any]:
    """根据涨停生态 + 高度 + 炸板/晋级 判定市场状态。"""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    zt = max(0, _i(zt_count))
    dt = max(0, _i(dt_count))
    br_n = max(0.0, _f(break_count))
    peak = max(0, _i(max_lbts))
    themes = max(0, _i(active_theme_n))
    promo = promote_rate
    break_rate = (br_n / zt) if zt > 0 else None

    evidence = _regime_evidence(zt, dt, peak, break_rate, br_n, promo, themes)

    # 粗分：过热 / 退潮 / 扩张 / 启动 / 混沌
    flags = _regime_flags(zt, peak, themes, break_rate, promo, th)
    state, confidence, state_evidence, risk_flags, contradicting = _select_regime(
        zt, peak, themes, previous_state, flags, th
    )
    evidence.extend(state_evidence)

    if dt >= max(8, zt * 0.15) and zt > 0:
        risk_flags.append("ELEVATED_LIMIT_DOWN")
        contradicting.append(f"跌停偏多({dt})")
        if state in ("EXPANSION", "IGNITION"):
            confidence = max(0.35, confidence - 0.1)

    prev = previous_state if previous_state in STATES else None
    transition_reason = ""
    if prev and prev != state:
        transition_reason = f"{prev}→{state}"
    elif not prev:
        transition_reason = f"INIT→{state}"

    return {
        "market_state": state,
        "market_state_zh": STATE_ZH.get(state, state),
        "previous_state": prev,
        "state_confidence": round(confidence, 3),
        "evidence": evidence,
        "contradicting_evidence": contradicting,
        "risk_flags": risk_flags,
        "transition_reason": transition_reason,
        "asof": asof,
        "inputs": {
            "zt_count": zt,
            "dt_count": dt,
            "break_count": br_n,
            "break_rate": break_rate,
            "max_lbts": peak,
            "promote_rate": promo,
            "active_theme_n": themes,
        },
        "thresholds_ref": "DEFAULT_THRESHOLDS",
        "rule_version": "market-regime-p1-2026.12",
        "note": "阈值待独立验证；非最优实盘参数",
    }
