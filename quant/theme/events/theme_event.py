"""事件树 V2 包装：挂 theme_id + 事实层 + 证据层（不替换 Legacy 树构建）。"""
from __future__ import annotations

from typing import Any

from quant.analysis.theme_event_tree import build_event_tree
from quant.theme.master.theme_master import ThemeMasterStore

FACT_TYPES = (
    "LIMIT_UP",
    "REASON_TAG",
    "BOARD_HEIGHT",
    "NODE_SIZE",
    "COVERAGE",
)


def _code6(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def _resolve_theme(store: ThemeMasterStore, label: str) -> dict[str, Any] | None:
    resolved = store.resolve(label) if label else None
    if resolved is None and label:
        try:
            resolved = store.upsert_theme(label, source="event_tree_v2", theme_level="L3")
        except Exception:
            resolved = None
    return resolved


def _node_facts_evidence(
    node: dict[str, Any], asof: str | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    facts = [
        {"fact_type": "NODE_SIZE", "value": node.get("count"), "unit": "stocks", "asof": asof},
        {"fact_type": "BOARD_HEIGHT", "value": node.get("max_lbts"), "unit": "lbts", "asof": asof},
    ]
    evidence = []
    for stock in node.get("stocks") or []:
        code = _code6(stock.get("code"))
        if not code:
            continue
        facts.append(
            {"fact_type": "LIMIT_UP", "stock_code": code, "value": stock.get("lbts"), "asof": asof}
        )
        if stock.get("reason") or stock.get("theme"):
            facts.append(
                {
                    "fact_type": "REASON_TAG",
                    "stock_code": code,
                    "value": stock.get("reason") or stock.get("theme"),
                    "source": stock.get("source") or "ladder",
                    "asof": asof,
                }
            )
        evidence.append(
            {
                "kind": "stock_limit_up",
                "stock_code": code,
                "stock_name": stock.get("name"),
                "lbts": stock.get("lbts"),
                "reason": stock.get("reason"),
                "primary": bool(stock.get("primary")),
                "source": stock.get("source") or "ladder",
            }
        )
    return facts, evidence


def _enrich_node(
    node: dict[str, Any], store: ThemeMasterStore, raw: dict[str, Any], asof: str | None
) -> dict[str, Any]:
    label = str(node.get("label") or "").strip()
    resolved = _resolve_theme(store, label)
    facts, evidence = _node_facts_evidence(node, asof)
    return {
        "id": node.get("id"),
        "label": label,
        "theme_id": (resolved or {}).get("theme_id"),
        "theme_name": (resolved or {}).get("theme_name") or label,
        "count": node.get("count"),
        "max_lbts": node.get("max_lbts"),
        "stocks": node.get("stocks"),
        "facts": facts,
        "evidence": evidence,
        "confidence": _node_confidence(raw, node),
    }


def enrich_event_tree_v2(
    stocks: list[dict[str, Any]],
    *,
    reasons_by_code: dict[str, dict[str, Any]] | None = None,
    asof: str | None = None,
    store: ThemeMasterStore | None = None,
    min_node_size: int = 1,
) -> dict[str, Any]:
    """Legacy build_event_tree + theme_id 解析 + 节点事实/证据。"""
    raw = build_event_tree(
        stocks, reasons_by_code=reasons_by_code, min_node_size=min_node_size
    )
    st = store or ThemeMasterStore()
    # 确保主数据可解析
    try:
        if not st.list_themes(limit=1):
            st.seed_from_alias_json()
    except Exception:
        pass

    nodes_out = [_enrich_node(node, st, raw, asof) for node in raw.get("nodes") or []]

    coverage = float(raw.get("reason_coverage") or 0)
    facts_global = [
        {
            "fact_type": "COVERAGE",
            "value": coverage,
            "zt_total": raw.get("zt_total"),
            "reason_hit": raw.get("reason_hit"),
            "asof": asof,
        }
    ]

    return {
        "ok": bool(raw.get("ok", True)),
        "asof": asof,
        "degraded": bool(raw.get("degraded")),
        "degraded_reason": raw.get("degraded_reason") or "",
        "zt_total": raw.get("zt_total"),
        "reason_hit": raw.get("reason_hit"),
        "reason_coverage": coverage,
        "node_count": len(nodes_out),
        "nodes": nodes_out,
        "untagged": raw.get("untagged") or [],
        "facts": facts_global,
        "quality": {
            "status": "WARN" if raw.get("degraded") else "PASS",
            "missing_fields": ["reason"] if raw.get("degraded") else [],
            "stale_sources": [],
        },
        "rule_version": "theme-event-p3-2026.12",
        "legacy_compatible": True,
    }


def _node_confidence(raw: dict[str, Any], node: dict[str, Any]) -> float:
    cov = float(raw.get("reason_coverage") or 0)
    n = int(node.get("count") or 0)
    h = int(node.get("max_lbts") or 0)
    base = 0.4 + 0.3 * min(1.0, cov) + 0.15 * min(1.0, n / 5) + 0.15 * min(1.0, h / 3)
    return round(min(0.95, base), 3)
