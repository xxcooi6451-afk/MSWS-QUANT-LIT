"""AI 题材关系审核工作流。

规则：
- AI_CANDIDATE 默认 DRAFT / PENDING_REVIEW，不得直接 APPROVED
- 人工通过：先升格业务关系类型，再 APPROVED（可一步 promote）
- 驳回 → REJECTED；过期 → EXPIRED
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from quant.theme.master.theme_membership import (
    RELATION_TYPES,
    REVIEW_STATUSES,
    ThemeMembershipStore,
)

# 允许从 AI 升格到的业务类型
PROMOTE_TYPES = (
    "MAIN_BUSINESS",
    "BUSINESS",
    "SUPPLY_CHAIN",
    "INDIRECT",
    "MARKET_CONCEPT",
    "EVENT_RELATED",
)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def submit_ai_candidate(
    store: ThemeMembershipStore,
    *,
    theme_id: str,
    stock_code: str,
    confidence: float = 0.5,
    evidence_source: str = "ai_mine",
    evidence_text: str = "",
    asof: str | None = None,
) -> dict[str, Any]:
    """登记 AI 候选：强制 AI_CANDIDATE + PENDING_REVIEW。"""
    return store.add(
        theme_id,
        stock_code,
        "AI_CANDIDATE",
        review_status="PENDING_REVIEW",
        confidence=confidence,
        evidence_source=evidence_source,
        evidence_text=evidence_text,
        asof=asof,
    )


def list_pending_reviews(
    store: ThemeMembershipStore | None = None,
    *,
    theme_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    store = store or ThemeMembershipStore()
    if theme_id:
        rows = store.list_for_theme(theme_id, limit=limit * 2)
    else:
        # 无全局 list 时：空；调用方应按题材扫。保留扩展点。
        rows = []
        if hasattr(store, "list_pending"):
            rows = store.list_pending(limit=limit)  # type: ignore[attr-defined]
    out = [
        r
        for r in rows
        if str(r.get("review_status") or "").upper()
        in ("DRAFT", "PENDING_REVIEW")
        and str(r.get("relation_type") or "").upper() == "AI_CANDIDATE"
    ]
    return out[:limit]


def promote_ai_relation(
    store: ThemeMembershipStore,
    relation_id: str,
    *,
    new_relation_type: str,
    reviewer: str = "",
    note: str = "",
) -> dict[str, Any]:
    """AI_CANDIDATE → 业务类型 + APPROVED（审计字段写入 evidence_text 追加）。"""
    rt = str(new_relation_type or "").upper()
    if rt not in PROMOTE_TYPES:
        raise ValueError(f"invalid promote type: {new_relation_type}")
    if rt == "AI_CANDIDATE":
        raise ValueError("不得升格为 AI_CANDIDATE")
    row = store.get(relation_id)
    if not row:
        raise FileNotFoundError(relation_id)
    if str(row.get("relation_type") or "").upper() != "AI_CANDIDATE":
        raise PermissionError("仅 AI_CANDIDATE 可通过 promote 审核")
    if str(row.get("review_status") or "").upper() == "APPROVED":
        raise PermissionError("已是 APPROVED")

    audit = f"[promote {_now()} by {reviewer or 'reviewer'} → {rt}] {note}".strip()
    old_ev = str(row.get("evidence_text") or "")
    new_ev = (old_ev + "\n" + audit).strip() if old_ev else audit

    # 直接 SQL 更新类型 + 状态（绕过 set_review_status 对 AI+APPROVED 的硬拦）
    from quant.theme.master.db import connect

    with connect(store.path) as conn:
        conn.execute(
            """
            UPDATE theme_stock_relation
            SET relation_type=?, review_status='APPROVED', evidence_text=?
            WHERE relation_id=?
            """,
            (rt, new_ev, relation_id),
        )
        conn.commit()
    out = store.get(relation_id) or {}
    out["audit"] = {
        "action": "PROMOTE_APPROVE",
        "reviewer": reviewer,
        "note": note,
        "from_type": "AI_CANDIDATE",
        "to_type": rt,
        "at": _now(),
    }
    return out


def reject_ai_relation(
    store: ThemeMembershipStore,
    relation_id: str,
    *,
    reviewer: str = "",
    note: str = "",
) -> dict[str, Any]:
    row = store.get(relation_id)
    if not row:
        raise FileNotFoundError(relation_id)
    audit = f"[reject {_now()} by {reviewer or 'reviewer'}] {note}".strip()
    old_ev = str(row.get("evidence_text") or "")
    new_ev = (old_ev + "\n" + audit).strip() if old_ev else audit
    from quant.theme.master.db import connect

    with connect(store.path) as conn:
        conn.execute(
            """
            UPDATE theme_stock_relation
            SET review_status='REJECTED', evidence_text=?
            WHERE relation_id=?
            """,
            (new_ev, relation_id),
        )
        conn.commit()
    out = store.get(relation_id) or {}
    out["audit"] = {
        "action": "REJECT",
        "reviewer": reviewer,
        "note": note,
        "at": _now(),
    }
    return out


def review_checklist(row: dict[str, Any] | None) -> dict[str, Any]:
    """审核清单：通过项 / 阻塞项。"""
    r = row or {}
    checks = []
    rt = str(r.get("relation_type") or "").upper()
    rs = str(r.get("review_status") or "").upper()
    checks.append(
        {
            "id": "not_direct_ai_approve",
            "pass": not (rt == "AI_CANDIDATE" and rs == "APPROVED"),
            "note": "AI 候选不得直接 APPROVED",
        }
    )
    checks.append(
        {
            "id": "has_evidence",
            "pass": bool(r.get("evidence_text") or r.get("evidence_source")),
            "note": "需有证据来源或说明",
        }
    )
    checks.append(
        {
            "id": "valid_theme",
            "pass": bool(r.get("theme_id")),
            "note": "需绑定 theme_id",
        }
    )
    checks.append(
        {
            "id": "valid_code",
            "pass": len(str(r.get("stock_code") or "")) == 6,
            "note": "股票代码合法",
        }
    )
    conf = r.get("relation_confidence")
    try:
        conf_ok = conf is None or float(conf) >= 0.3
    except (TypeError, ValueError):
        conf_ok = False
    checks.append(
        {
            "id": "confidence_floor",
            "pass": conf_ok,
            "note": "置信度不宜过低（≥0.3）",
        }
    )
    blocked = [c for c in checks if not c["pass"]]
    return {
        "ok": not blocked,
        "checks": checks,
        "blocked": blocked,
        "allowed_promote_types": list(PROMOTE_TYPES),
        "review_statuses": list(REVIEW_STATUSES),
        "relation_types": list(RELATION_TYPES),
    }
