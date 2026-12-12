"""每日题材研究报告（结构化 JSON，非营销文案）。"""
from __future__ import annotations

from typing import Any

from quant.theme.adapters.legacy_adapter import v2_envelope
from quant.theme.services.p2_analyze import analyze_themes_p2


def build_daily_theme_report(
    radar: dict[str, Any],
    *,
    persist_rows: list[dict[str, Any]] | None = None,
    pipeline: dict[str, Any] | list | None = None,
) -> dict[str, Any]:
    p2 = analyze_themes_p2(
        radar, persist_rows=persist_rows, pipeline=pipeline
    )
    asof = p2.get("asof")
    market = p2.get("market") or {}
    themes = list(p2.get("themes") or [])
    cands = list(p2.get("candidates") or [])

    mainlines = []
    for t in themes:
        ml = t.get("mainline") or {}
        level = ml.get("mainline_level")
        if level in ("STRENGTHENING", "CONFIRMED", "CANDIDATE", "DIVERGING"):
            mainlines.append(
                {
                    "theme_id": t.get("theme_id"),
                    "theme_name": t.get("theme_name"),
                    "mainline_level": level,
                    "lifecycle": ml.get("lifecycle"),
                    "daily_heat": t.get("daily_heat_score"),
                    "persistence": t.get("persistence_score"),
                    "evidence": (ml.get("supporting_evidence") or [])[:5],
                    "risks": (ml.get("risk_flags") or [])[:5],
                }
            )

    by_ch: dict[str, int] = {}
    for c in cands:
        ch = str(c.get("candidate_channel") or "")
        by_ch[ch] = by_ch.get(ch, 0) + 1

    summary = {
        "asof": asof,
        "market_state": market.get("market_state"),
        "market_evidence": (market.get("evidence") or [])[:5],
        "mainline_n": len(mainlines),
        "candidate_n": len(cands),
        "candidates_by_channel": by_ch,
        "risk_level": (p2.get("risk") or {}).get("level"),
    }
    return {
        "asof": asof,
        "summary": summary,
        "market": market,
        "mainlines": mainlines,
        "top_candidates": cands[:20],
        "risk": p2.get("risk"),
        "sections": [
            {"id": "market", "title": "市场环境"},
            {"id": "mainlines", "title": "主线判断"},
            {"id": "candidates", "title": "个股候选"},
            {"id": "risk", "title": "风险提示"},
        ],
        "disclaimer": "研究报告，不构成交易指令；候选状态≠买入信号",
        "rule_version": "daily-report-p3-2026.12",
    }


def daily_report_envelope(radar: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    payload = build_daily_theme_report(radar, **kwargs)
    return v2_envelope(
        payload,
        asof=payload.get("asof"),
        quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
    )
