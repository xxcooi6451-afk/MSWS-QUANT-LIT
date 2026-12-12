"""冲突分类器：规则优先（浪 2）。"""
from __future__ import annotations

from typing import Any

from quant.services.stock_research.schema import CONFLICT_TYPES


def classify_conflicts(
    track_conflicts: list[dict[str, Any]] | None = None,
    *,
    tracks: dict[str, Any] | None = None,
    data_quality: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """把分轨对立升级为 typed contradictions。

    类型：data_source / time / definition / fact / opinion / model。
    事实冲突 ``severity=fact`` → ``severity_level=hard``；观点冲突允许并存。
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    for c in track_conflicts or []:
        if not isinstance(c, dict):
            continue
        detail = str(c.get("detail") or f"{c.get('a')} vs {c.get('b')}")
        key = f"fact:{detail}"
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "type": "fact",
            "severity_level": "hard",
            "a": c.get("a"),
            "b": c.get("b"),
            "detail": detail,
            "action": "downgrade_status",
        })

    # 数据源质量冲突
    dq = dict(data_quality or {})
    stale = [
        name for name, meta in dq.items()
        if isinstance(meta, dict) and meta.get("status") == "stale"
    ]
    missing = [
        name for name, meta in dq.items()
        if isinstance(meta, dict) and meta.get("status") in ("empty", "source_unavailable")
    ]
    for name in stale:
        key = f"time:{name}"
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "type": "time",
            "severity_level": "soft",
            "a": name,
            "b": "as_of",
            "detail": f"{name} 观测过期",
            "action": "disclose_gap",
        })
    for name in missing:
        key = f"data_source:{name}"
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "type": "data_source",
            "severity_level": "soft",
            "a": name,
            "b": "required",
            "detail": f"{name} 不可用",
            "action": "disclose_gap",
        })

    # 观点层：分轨 stance 不一致但未形成 hard 对立时标 opinion
    track_map = dict(tracks or {})
    stances = {
        k: (v.get("stance") if isinstance(v, dict) else getattr(v, "stance", None))
        for k, v in track_map.items()
    }
    usable = {k: s for k, s in stances.items() if s in ("positive", "negative", "neutral")}
    if (
        "positive" in usable.values()
        and "negative" in usable.values()
        and not any(x.get("type") == "fact" for x in out)
    ):
        out.append({
            "type": "opinion",
            "severity_level": "soft",
            "a": "bull_tracks",
            "b": "bear_tracks",
            "detail": "分轨观点并存",
            "action": "allow_coexist",
        })

    for row in out:
        if row.get("type") not in CONFLICT_TYPES:
            row["type"] = "opinion"
    return out


def has_hard_fact_conflict(contradictions: list[dict[str, Any]] | None) -> bool:
    return any(
        isinstance(c, dict)
        and c.get("type") == "fact"
        and c.get("severity_level") == "hard"
        for c in (contradictions or [])
    )


__all__ = ["classify_conflicts", "has_hard_fact_conflict"]
