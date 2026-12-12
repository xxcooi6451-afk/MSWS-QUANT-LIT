"""主线等级 × 生命周期（P1）。

主线等级与 lifecycle 独立：
  CONFIRMED + DIVERGE = 仍是主线但内部分歧。
"""
from __future__ import annotations

from typing import Any

from quant.analysis.theme_structure import (
    LIFECYCLE_LABEL_ZH,
    label_lifecycle,
)

MAINLINE_LEVELS = (
    "POTENTIAL",
    "CANDIDATE",
    "CONFIRMED",
    "STRENGTHENING",
    "DIVERGING",
    "DECLINING",
    "ENDED",
)

MAINLINE_ZH = {
    "POTENTIAL": "潜在主线",
    "CANDIDATE": "主线候选",
    "CONFIRMED": "主线确认",
    "STRENGTHENING": "主线强化",
    "DIVERGING": "主线分歧",
    "DECLINING": "主线衰退",
    "ENDED": "主线结束",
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


def _mainline_lifecycle(
    *,
    activity_state: str | None,
    streak: int,
    max_streak: int,
    zt: int,
    peak: int,
    rotation_tag: str,
    break_rate: float | None,
    promote_rate: float | None,
) -> tuple[bool, str, str]:
    active = activity_state not in ("DORMANT", None) and (
        activity_state in ("ACTIVE", "WEAKENING", "REACTIVATED")
        or streak > 0
        or zt > 0
    )
    if activity_state == "DORMANT":
        active = False
    lifecycle = label_lifecycle(
        streak=streak,
        max_streak=max_streak,
        active=active or zt > 0,
        tag=rotation_tag,
        zt_count=zt,
        break_rate=break_rate,
        promote_rate=promote_rate,
        has_height_board=peak >= 2,
    )
    return active, lifecycle, LIFECYCLE_LABEL_ZH.get(lifecycle, lifecycle)


def _mainline_dimensions(
    *,
    heat: float,
    persistence: float,
    structure: float,
    zt: int,
    peak: int,
    fund_missing: bool,
    lifecycle: str,
    break_rate: float | None,
    data_quality_status: str | None,
) -> tuple[dict[str, float], float, bool]:
    dq = (data_quality_status or "PASS").upper()
    quality_blocks = dq == "FAIL" or (
        fund_missing and dq == "WARN" and persistence < 40
    )
    fund = 40.0 if fund_missing else min(100.0, heat * 0.9)
    diffuse = min(100.0, zt * 12.0 + (15 if peak >= 2 else 0))
    ladder = min(100.0, peak * 18.0 + zt * 5.0)
    resist = 70.0
    if break_rate is not None:
        resist = max(20.0, 90.0 - float(break_rate) * 100.0)
    if lifecycle == "diverge":
        resist = min(resist, 45.0)
    dims = {
        "persistence": round(persistence, 1),
        "fund_participation": round(fund, 1),
        "diffusion": round(diffuse, 1),
        "core_identity": round(structure, 1),
        "ladder_completeness": round(ladder, 1),
        "divergence_resilience": round(resist, 1),
    }
    return dims, sum(dims.values()) / 6.0, quality_blocks


def _confirmed_mainline_level(
    *,
    heat: float,
    persistence: float,
    structure: float,
    streak: int,
    zt: int,
    peak: int,
    promote_rate: float | None,
    quality_blocks: bool,
    supporting: list[str],
) -> str | None:
    confirmed = (
        persistence >= 55
        and structure >= 50
        and heat >= 45
        and streak >= 2
        and zt >= 2
        and peak >= 2
        and not quality_blocks
    )
    if not confirmed:
        return None
    if persistence >= 70 and structure >= 60 and heat >= 55 and (promote_rate or 0) >= 0.3:
        supporting.append("持续/结构/热度/晋级同步偏强")
        return "STRENGTHENING"
    supporting.append("多维过线且非单日脉冲（streak≥2）")
    return "CONFIRMED"


def _base_mainline_level(
    *,
    active: bool,
    activity_state: str | None,
    lifecycle: str,
    previous_level: str | None,
    streak: int,
    max_streak: int,
    zt: int,
    peak: int,
    heat: float,
    persistence: float,
    structure: float,
    promote_rate: float | None,
    quality_blocks: bool,
    avg_dim: float,
    supporting: list[str],
    contradicting: list[str],
) -> str:
    if not active and activity_state == "DORMANT" and streak == 0 and zt == 0:
        supporting.append("不在活跃集合")
        if previous_level in ("CONFIRMED", "STRENGTHENING", "DIVERGING", "DECLINING"):
            return "ENDED"
        return "POTENTIAL"
    if activity_state == "WEAKENING" or lifecycle == "fade":
        supporting.append("活跃走弱或生命周期退潮")
        return "DECLINING"
    if lifecycle == "diverge" and (
        previous_level in ("CONFIRMED", "STRENGTHENING", "CANDIDATE") or avg_dim >= 55
    ):
        supporting.append("生命周期分歧且仍具主线基础")
        contradicting.append("内部分歧上升")
        return "DIVERGING"
    confirmed = _confirmed_mainline_level(
        heat=heat,
        persistence=persistence,
        structure=structure,
        streak=streak,
        zt=zt,
        peak=peak,
        promote_rate=promote_rate,
        quality_blocks=quality_blocks,
        supporting=supporting,
    )
    if confirmed:
        return confirmed
    if persistence >= 40 and (heat >= 40 or zt >= 2) and (streak >= 1 or max_streak >= 2):
        supporting.append("持续与热度初具，待更多扩散/结构证据")
        return "CANDIDATE"
    if heat >= 35 or zt >= 1:
        supporting.append("有当日活跃，持续性不足")
    else:
        supporting.append("证据不足，保持潜在")
    return "POTENTIAL"


def _apply_mainline_gates(
    level: str,
    *,
    quality_blocks: bool,
    rank_state: str | None,
    contradicting: list[str],
    risk_flags: list[str],
) -> str:
    if quality_blocks and level in ("CONFIRMED", "STRENGTHENING"):
        contradicting.append("数据质量不足，限制主线确认升级")
        risk_flags.append("DATA_QUALITY_GATE")
        level = "CANDIDATE"
    if rank_state == "OUT_OF_RANK" and level in ("STRENGTHENING", "CONFIRMED"):
        contradicting.append("已跌出排名范围")
        if level == "STRENGTHENING":
            return "CONFIRMED"
    return level


def _mainline_result(
    *,
    theme_id: str | None,
    asof: str | None,
    level: str,
    lifecycle: str,
    lifecycle_zh: str,
    daily_heat: float | None,
    persistence: float | None,
    structure_quality: float | None,
    heat: float,
    pers: float,
    struct: float,
    dims: dict[str, float],
    confidence: float,
    supporting: list[str],
    contradicting: list[str],
    risk_flags: list[str],
    previous_level: str | None,
) -> dict[str, Any]:
    return {
        "theme_id": theme_id,
        "asof": asof,
        "mainline_level": level,
        "mainline_level_zh": MAINLINE_ZH.get(level, level),
        "lifecycle": lifecycle,
        "lifecycle_zh": lifecycle_zh,
        "daily_heat": heat if daily_heat is not None else None,
        "persistence": pers if persistence is not None else None,
        "structure_quality": struct if structure_quality is not None else None,
        "dims6": dims,
        "confidence": round(confidence, 3),
        "supporting_evidence": supporting,
        "contradicting_evidence": contradicting,
        "risk_flags": risk_flags,
        "transition_reason": f"{previous_level or 'INIT'}→{level}",
        "previous_level": previous_level,
        "rule_version": "mainline-p1-2026.12",
        "note": "确认阈值可配置；质量门禁可限制升级",
    }


def classify_mainline(
    *,
    daily_heat: float | None = None,
    persistence: float | None = None,
    structure_quality: float | None = None,
    streak: int = 0,
    max_streak: int = 0,
    zt_count: int = 0,
    max_lbts: int = 0,
    activity_state: str | None = None,
    rank_state: str | None = None,
    rotation_tag: str = "",
    break_rate: float | None = None,
    promote_rate: float | None = None,
    data_quality_status: str | None = None,
    fund_missing: bool = False,
    previous_level: str | None = None,
    theme_id: str | None = None,
    asof: str | None = None,
) -> dict[str, Any]:
    """多证据主线判定；质量差时限制升级。"""
    heat = _f(daily_heat)
    pers = _f(persistence)
    struct = _f(structure_quality)
    st = max(0, _i(streak))
    mst = max(0, _i(max_streak))
    zt = max(0, _i(zt_count))
    peak = max(0, _i(max_lbts))

    supporting: list[str] = []
    contradicting: list[str] = []
    risk_flags: list[str] = []

    active, lifecycle, lifecycle_zh = _mainline_lifecycle(
        activity_state=activity_state, streak=st, max_streak=mst, zt=zt,
        peak=peak, rotation_tag=rotation_tag, break_rate=break_rate,
        promote_rate=promote_rate,
    )

    dims, avg_dim, quality_blocks_confirm = _mainline_dimensions(
        heat=heat, persistence=pers, structure=struct, zt=zt, peak=peak,
        fund_missing=fund_missing, lifecycle=lifecycle,
        break_rate=break_rate, data_quality_status=data_quality_status,
    )
    level = _base_mainline_level(
        active=active, activity_state=activity_state, lifecycle=lifecycle,
        previous_level=previous_level, streak=st, max_streak=mst, zt=zt,
        peak=peak, heat=heat, persistence=pers, structure=struct,
        promote_rate=promote_rate, quality_blocks=quality_blocks_confirm,
        avg_dim=avg_dim, supporting=supporting, contradicting=contradicting,
    )

    level = _apply_mainline_gates(
        level, quality_blocks=quality_blocks_confirm, rank_state=rank_state,
        contradicting=contradicting, risk_flags=risk_flags,
    )

    if fund_missing:
        risk_flags.append("FUND_EVIDENCE_MISSING")
    if break_rate is not None and break_rate >= 0.4:
        risk_flags.append("HIGH_BREAK_RATE")

    conf = min(0.85, 0.35 + avg_dim / 200.0 + (0.1 if st >= 2 else 0))
    if risk_flags:
        conf = max(0.3, conf - 0.1 * len(risk_flags))

    prev = previous_level if previous_level in MAINLINE_LEVELS else None
    return _mainline_result(
        theme_id=theme_id, asof=asof, level=level, lifecycle=lifecycle,
        lifecycle_zh=lifecycle_zh, daily_heat=daily_heat,
        persistence=persistence, structure_quality=structure_quality,
        heat=heat, pers=pers, struct=struct, dims=dims, confidence=conf,
        supporting=supporting, contradicting=contradicting,
        risk_flags=risk_flags, previous_level=prev,
    )
