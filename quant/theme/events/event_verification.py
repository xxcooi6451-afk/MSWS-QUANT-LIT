"""事件树次日验证 → V2 证据摘要（包装 Legacy verify，不重写行情拉取）。"""
from __future__ import annotations

from typing import Any


def _verification_row(item: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    label = str(item.get("label") or item.get("theme") or item.get("node") or "")
    return {
        "label": label,
        "theme_id": meta.get("theme_id") or item.get("theme_id"),
        "hit": item.get("hit"),
        "hit_rate": item.get("hit_rate") or item.get("promote_rate"),
        "n": item.get("n") or item.get("count") or meta.get("count"),
        "evidence": meta.get("evidence") or [],
        "legacy": {
            key: item.get(key)
            for key in ("status", "next_date", "details", "message")
            if key in item
        },
    }


def _verification_rows(
    legacy: dict[str, Any], nodes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_label = {str(node.get("label") or ""): node for node in nodes}
    return [
        _verification_row(item, by_label.get(
            str(item.get("label") or item.get("theme") or item.get("node") or "")
        ) or {})
        for item in legacy.get("nodes") or legacy.get("results") or legacy.get("items") or []
        if isinstance(item, dict)
    ]


def summarize_event_verify(
    legacy_verify: dict[str, Any] | None,
    *,
    asof: str | None = None,
    event_tree_v2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把现有 event_tree verify 结果收成可追溯摘要。"""
    lv = legacy_verify or {}
    nodes = list((event_tree_v2 or {}).get("nodes") or [])
    rows = _verification_rows(lv, nodes)

    ok = lv.get("ok")
    if ok is None:
        ok = True
    return {
        "asof": asof or lv.get("asof") or lv.get("date"),
        "ok": bool(ok),
        "degraded": bool(lv.get("degraded") or (event_tree_v2 or {}).get("degraded")),
        "summary": {
            "node_n": len(rows),
            "hit_n": sum(1 for r in rows if r.get("hit")),
            "source": "legacy_event_tree_verify",
        },
        "nodes": rows,
        "raw_keys": sorted(lv.keys())[:20],
        "rule_version": "event-verify-p3-2026.12",
    }
