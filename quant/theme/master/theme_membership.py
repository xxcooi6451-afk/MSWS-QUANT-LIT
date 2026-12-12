"""题材–个股关系（含 AI 候选审核态）。"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quant.theme.master.db import connect, db_path

RELATION_TYPES = (
    "MAIN_BUSINESS",
    "BUSINESS",
    "SUPPLY_CHAIN",
    "INDIRECT",
    "MARKET_CONCEPT",
    "EVENT_RELATED",
    "AI_CANDIDATE",
)

REVIEW_STATUSES = (
    "DRAFT",
    "PENDING_REVIEW",
    "APPROVED",
    "REJECTED",
    "EXPIRED",
)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_code(code: str) -> str:
    s = "".join(c for c in str(code or "") if c.isdigit())
    return s[-6:].zfill(6) if s else ""


class ThemeMembershipStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = db_path(path)

    def add(
        self,
        theme_id: str,
        stock_code: str,
        relation_type: str = "MARKET_CONCEPT",
        *,
        review_status: str = "DRAFT",
        confidence: float = 0.5,
        evidence_source: str = "",
        evidence_text: str = "",
        asof: str | None = None,
        relation_id: str | None = None,
    ) -> dict[str, Any]:
        code = _norm_code(stock_code)
        if len(code) != 6:
            raise ValueError("invalid stock_code")
        rt = str(relation_type or "").upper()
        if rt not in RELATION_TYPES:
            raise ValueError(f"invalid relation_type: {relation_type}")
        rs = str(review_status or "DRAFT").upper()
        if rs not in REVIEW_STATUSES:
            raise ValueError(f"invalid review_status: {review_status}")
        # AI 候选不得直接 APPROVED
        if rt == "AI_CANDIDATE" and rs == "APPROVED":
            raise PermissionError("AI_CANDIDATE 不得直接 APPROVED")
        day = (asof or _now()[:10])[:10]
        rid = relation_id or f"tsr_{uuid.uuid4().hex[:12]}"
        with connect(self.path) as conn:
            conn.execute(
                """
                INSERT INTO theme_stock_relation (
                  relation_id, theme_id, stock_code, relation_type,
                  relation_confidence, evidence_source, evidence_text,
                  valid_from, known_from, review_status, version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rid,
                    theme_id,
                    code,
                    rt,
                    float(confidence),
                    evidence_source,
                    evidence_text,
                    day,
                    day,
                    rs,
                    "1",
                ),
            )
            conn.commit()
        return self.get(rid) or {"relation_id": rid}

    def get(self, relation_id: str) -> dict[str, Any] | None:
        with connect(self.path) as conn:
            row = conn.execute(
                "SELECT * FROM theme_stock_relation WHERE relation_id=?",
                (relation_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_for_theme(
        self,
        theme_id: str,
        *,
        approved_only: bool = False,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(2000, int(limit)))
        with connect(self.path) as conn:
            if approved_only:
                rows = conn.execute(
                    """
                    SELECT * FROM theme_stock_relation
                    WHERE theme_id=? AND review_status='APPROVED'
                    ORDER BY stock_code LIMIT ?
                    """,
                    (theme_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM theme_stock_relation
                    WHERE theme_id=?
                    ORDER BY stock_code LIMIT ?
                    """,
                    (theme_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def list_pending(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """待审 AI/草稿关系。"""
        limit = max(1, min(500, int(limit)))
        with connect(self.path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM theme_stock_relation
                WHERE review_status IN ('DRAFT','PENDING_REVIEW')
                ORDER BY known_from DESC, relation_id
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_review_status(
        self, relation_id: str, review_status: str
    ) -> dict[str, Any]:
        rs = str(review_status or "").upper()
        if rs not in REVIEW_STATUSES:
            raise ValueError(f"invalid review_status: {review_status}")
        row = self.get(relation_id)
        if not row:
            raise FileNotFoundError(relation_id)
        if row.get("relation_type") == "AI_CANDIDATE" and rs == "APPROVED":
            # 允许人工审核通过：先改类型为 MARKET_CONCEPT 再 APPROVED 更安全；
            # P0：要求调用方显式改类型；此处禁止直接 APPROVED。
            raise PermissionError(
                "请先将 relation_type 从 AI_CANDIDATE 调整为业务类型后再 APPROVED"
            )
        with connect(self.path) as conn:
            conn.execute(
                "UPDATE theme_stock_relation SET review_status=? WHERE relation_id=?",
                (rs, relation_id),
            )
            conn.commit()
        return self.get(relation_id) or {}
