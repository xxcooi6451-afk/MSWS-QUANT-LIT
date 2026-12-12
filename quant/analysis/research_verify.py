"""研究假说验证：复用题材 verify 存储，分轨 meta + 命中率校准权重。

metric 默认 next_close_premium（与 ThemeVerifyStore.METRICS 对齐）；
horizon / kill / case_type 写入 meta，供分轨统计与权重反校准。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def _verify_metric(hyp: dict[str, Any]) -> str:
    metric = str(hyp.get("metric") or "next_close_premium")
    # ThemeVerifyStore 仅接受 promote / next_open_premium / next_close_premium
    if metric not in ("promote", "next_open_premium", "next_close_premium"):
        return "next_close_premium"
    return metric


def _draft_meta(
    *,
    recommendation: str,
    confidence: float,
    case_type: str,
    case: dict[str, Any],
    horizon: int,
    kill: str,
    synthesis: dict[str, Any],
) -> dict[str, Any]:
    return {
        "source": "research",
        "recommendation": recommendation,
        "confidence": confidence,
        "case_type": case_type,
        "structure_role": case.get("structure_role"),
        "horizon_days": horizon,
        "kill": kill,
        "soft_stance": recommendation,
        "position_envelope": synthesis.get("position_envelope"),
        "conflicts": synthesis.get("conflicts"),
        "tracks": {
            k: (v.get("stance") if isinstance(v, dict) else None)
            for k, v in (synthesis.get("tracks") or {}).items()
        },
    }


def draft_hypothesis_from_report(
    *,
    symbol: str,
    recommendation: str,
    confidence: float,
    case: dict[str, Any] | None = None,
    synthesis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从研究报告生成可写入 verify 的假说载荷。"""
    case = dict(case or {})
    synthesis = dict(synthesis or {})
    hyp = dict(synthesis.get("hypothesis") or {})
    horizon = int(hyp.get("horizon_days") or case.get("holding_horizon_days") or 5)
    kill = str(hyp.get("kill") or case.get("kill_criteria") or "关键假设被证伪")
    case_type = str(case.get("case_type") or hyp.get("case_type") or "trend")
    track = str(hyp.get("track") or f"research_{case_type}")
    metric = _verify_metric(hyp)

    theme_name = str(case.get("theme_label") or symbol)
    thesis = str(
        hyp.get("thesis")
        or f"{symbol} 软立场={recommendation} case={case_type} → {horizon}日验证"
    )
    return {
        "theme_id": str(case.get("theme_id") or theme_name or symbol),
        "theme_name": theme_name,
        "hypothesis": thesis,
        "universe": [str(symbol).replace(".", "")[-6:]],
        "metric": metric,
        "track": track,
        "prefer_structure": False,
        "threshold": 0.0,
        "meta": _draft_meta(
            recommendation=recommendation,
            confidence=confidence,
            case_type=case_type,
            case=case,
            horizon=horizon,
            kill=kill,
            synthesis=synthesis,
        ),
    }


def _case_hits(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    by_case: dict[str, list[float]] = defaultdict(list)
    for row in rows or []:
        meta = dict(row.get("meta") or {})
        if meta.get("source") != "research" and not str(
            meta.get("track") or ""
        ).startswith("research"):
            track = str(meta.get("track") or "")
            if not track.startswith("research"):
                continue
        case_type = str(meta.get("case_type") or "trend")
        result = row.get("result") or {}
        hit = result.get("hit_rate")
        if hit is None and result.get("hit") is not None:
            hit = 1.0 if result.get("hit") else 0.0
        if hit is None:
            continue
        by_case[case_type].append(float(hit))
    return by_case


def _calibrate_case(
    case_type: str,
    hits: list[float],
    base_weights: dict[str, float] | None,
    min_n: int,
) -> tuple[dict[str, float] | None, str]:
    from quant.agent.case import ROLE_WEIGHTS

    if len(hits) < min_n:
        return None, f"{case_type}: n={len(hits)} < {min_n} 跳过"
    avg = sum(hits) / len(hits)
    base = dict(base_weights or ROLE_WEIGHTS.get(case_type, ROLE_WEIGHTS["trend"]))
    # 命中高：放大主导角色；命中低：向均匀 0.2 收缩
    blend = max(0.0, min(1.0, (avg - 0.4) / 0.4))  # 0.4→0, 0.8→1
    uniform = dict.fromkeys(base, 0.2)
    # 主导角色取当前权重最大者。
    dominant = max(base, key=base.get)
    boosted = dict(base)
    boosted[dominant] = min(0.45, boosted[dominant] + 0.08 * blend)
    total = sum(boosted.values()) or 1.0
    boosted = {k: round(v / total, 3) for k, v in boosted.items()}
    if avg < 0.45:
        mixed = {
            k: round(0.6 * uniform.get(k, 0.2) + 0.4 * base.get(k, 0.2), 3)
            for k in set(uniform) | set(base)
        }
        total = sum(mixed.values()) or 1.0
        calibrated = {k: round(v / total, 3) for k, v in mixed.items()}
        return calibrated, f"{case_type}: avg_hit={avg:.2f} → shrink to uniform blend"
    return boosted, f"{case_type}: avg_hit={avg:.2f} → boost {dominant}"


def calibrate_role_weights(
    rows: list[dict[str, Any]],
    *,
    base_weights: dict[str, float] | None = None,
    min_n: int = 5,
) -> dict[str, Any]:
    """按 research_* track 命中率微调角色权重（启发式，非在线学习）。

    规则：某 case_type 命中率高 → 强化该身份默认权重；低则向均衡靠拢。
    """
    by_case = _case_hits(rows)
    calibrated: dict[str, dict[str, float]] = {}
    notes: list[str] = []
    for case_type, hits in by_case.items():
        weights, note = _calibrate_case(case_type, hits, base_weights, min_n)
        notes.append(note)
        if weights is None:
            continue
        calibrated[case_type] = weights

    return {
        "ok": True,
        "n_cases": len(by_case),
        "calibrated": calibrated,
        "notes": notes,
        "raw_counts": {k: len(v) for k, v in by_case.items()},
    }


__all__ = [
    "draft_hypothesis_from_report",
    "calibrate_role_weights",
]
