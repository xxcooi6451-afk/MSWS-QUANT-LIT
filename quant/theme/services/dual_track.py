"""双轨对照：Legacy 雷达分 vs V2 三级分/主线（不把差异当策略优劣）。"""
from __future__ import annotations

from typing import Any

from quant.theme.adapters.legacy_adapter import enrich_radar_payload, v2_envelope
from quant.theme.services.p1_analyze import analyze_themes_p1


def compare_dual_track(
    radar: dict[str, Any],
    *,
    persist_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    enriched = enrich_radar_payload(dict(radar))
    p1 = analyze_themes_p1(radar, persist_rows=persist_rows)
    asof = p1.get("asof") or enriched.get("asof")
    rows = []
    for t in p1.get("themes") or []:
        legacy = t.get("legacy_score")
        heat = t.get("daily_heat_score")
        pers = t.get("persistence_score")
        struct = t.get("structure_quality_score")
        ml = (t.get("mainline") or {}).get("mainline_level")
        # 对照提示：仅描述差异，不做胜负裁决
        notes = []
        if legacy is not None and heat is not None:
            if float(legacy) >= 70 and float(heat or 0) < 45:
                notes.append("Legacy 高分但 V2 当日热度偏低")
            if float(legacy) < 40 and float(pers or 0) >= 60:
                notes.append("Legacy 偏低但 V2 持续强度偏高")
        rows.append(
            {
                "theme_id": t.get("theme_id"),
                "theme_name": t.get("theme_name"),
                "legacy_score": legacy,
                "daily_heat_score": heat,
                "persistence_score": pers,
                "structure_quality_score": struct,
                "mainline_level": ml,
                "activity_rank": t.get("activity_rank"),
                "notes": notes,
            }
        )
    return {
        "asof": asof,
        "market": p1.get("market"),
        "themes": rows,
        "n": len(rows),
        "disclaimer": "双轨差异仅供对照，不得直接作为策略优劣结论",
        "rule_version": "dual-track-p3-2026.12",
    }


def dual_track_envelope(radar: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    payload = compare_dual_track(radar, **kwargs)
    return v2_envelope(
        payload,
        asof=payload.get("asof"),
        quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
    )
