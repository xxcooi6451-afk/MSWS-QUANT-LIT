"""题材间关系（PARENT_OF / SAME_AS / …）。"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quant.theme.master.db import connect, db_path

RELATION_TYPES = (
    "PARENT_OF",
    "SAME_AS",
    "UPSTREAM_OF",
    "DOWNSTREAM_OF",
    "RELATED_TO",
    "DRIVEN_BY",
    "MARKET_LINKED",
)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class ThemeRelationStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = db_path(path)

    def add(
        self,
        source_theme_id: str,
        target_theme_id: str,
        relation_type: str,
        *,
        confidence: float = 1.0,
        source: str = "",
        evidence: str = "",
        asof: str | None = None,
        relation_id: str | None = None,
    ) -> dict[str, Any]:
        rt = str(relation_type or "").upper()
        if rt not in RELATION_TYPES:
            raise ValueError(f"invalid relation_type: {relation_type}")
        day = (asof or _now()[:10])[:10]
        rid = relation_id or f"rel_{uuid.uuid4().hex[:12]}"
        with connect(self.path) as conn:
            conn.execute(
                """
                INSERT INTO theme_relation (
                  relation_id, source_theme_id, target_theme_id, relation_type,
                  relation_confidence, source, evidence,
                  valid_from, known_from, version
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rid,
                    source_theme_id,
                    target_theme_id,
                    rt,
                    float(confidence),
                    source,
                    evidence,
                    day,
                    day,
                    "1",
                ),
            )
            conn.commit()
        return self.get(rid) or {"relation_id": rid}

    def get(self, relation_id: str) -> dict[str, Any] | None:
        with connect(self.path) as conn:
            row = conn.execute(
                "SELECT * FROM theme_relation WHERE relation_id=?",
                (relation_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_for(
        self, theme_id: str, *, limit: int = 200
    ) -> list[dict[str, Any]]:
        limit = max(1, min(1000, int(limit)))
        with connect(self.path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM theme_relation
                WHERE source_theme_id=? OR target_theme_id=?
                ORDER BY relation_type, source_theme_id
                LIMIT ?
                """,
                (theme_id, theme_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_all(self, *, limit: int = 500) -> list[dict[str, Any]]:
        limit = max(1, min(2000, int(limit)))
        with connect(self.path) as conn:
            rows = conn.execute(
                "SELECT * FROM theme_relation ORDER BY relation_type LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
