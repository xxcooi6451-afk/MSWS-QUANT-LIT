"""证据文档的不可变 SQLite 存储。"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from quant.db import connect, init_all

from .models import (
    EvidenceBundle,
    EvidenceDocument,
    EvidenceWriteResult,
    QuarantinedEvidence,
    canonical_timestamp,
    normalize_document_times,
)
from .pipeline import disclose_optional_gaps, validate_document


class EvidenceConflictError(ValueError):
    """同一证据标识试图指向不同内容。"""


def _canonical_as_of(value: str) -> str:
    if not str(value or "").strip():
        raise ValueError("as_of is required for point-in-time evidence views")
    return canonical_timestamp(value)


class EvidenceStore:
    """以文档标识和内容哈希提供幂等、不可覆盖的证据写入。"""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        init_all(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = cast("sqlite3.Connection", connect(self.db_path))
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def ingest(self, document: EvidenceDocument) -> EvidenceWriteResult:
        """写入文档；完全相同的重复采集不产生新版本。"""
        reasons = validate_document(document)
        if reasons:
            return self._quarantine(document, reasons)
        normalized = disclose_optional_gaps(normalize_document_times(document))
        payload = json.dumps(
            normalized.to_dict(), ensure_ascii=False, sort_keys=True,
        )
        with self._connect() as conn:
            existing = self._find_existing(conn, normalized)
            if existing is not None:
                persisted = EvidenceDocument.from_dict(
                    json.loads(existing["payload_json"]),
                )
                if self._same_version(persisted, normalized):
                    return EvidenceWriteResult(
                        status="duplicate",
                        document_id=existing["document_id"],
                    )
                raise EvidenceConflictError(
                    f"证据标识或内容哈希已存在但载荷不同: {document.document_id}",
                )
            revision_error = self._revision_error(conn, normalized)
            if revision_error:
                return self._quarantine(
                    document, (revision_error,), conn=conn,
                )
            conn.execute(
                """INSERT INTO evidence_document (
                    document_id, source, source_document_id, content_hash,
                    published_at, first_seen_at, available_at, ingested_at,
                    revision_of, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    normalized.document_id,
                    normalized.source,
                    normalized.source_document_id,
                    normalized.content_hash,
                    normalized.published_at,
                    normalized.first_seen_at,
                    normalized.available_at,
                    normalized.ingested_at,
                    normalized.revision_of,
                    payload,
                ),
            )
        return EvidenceWriteResult(
            status="stored", document_id=normalized.document_id,
        )

    @staticmethod
    def _find_existing(
        conn: sqlite3.Connection, document: EvidenceDocument,
    ) -> sqlite3.Row | None:
        row = conn.execute(
            """SELECT document_id, payload_json FROM evidence_document
            WHERE document_id = ?""",
            (document.document_id,),
        ).fetchone()
        if row is None:
            row = conn.execute(
                """SELECT document_id, payload_json FROM evidence_document
                WHERE source = ? AND source_document_id = ? AND content_hash = ?""",
                (
                    document.source,
                    document.source_document_id,
                    document.content_hash,
                ),
            ).fetchone()
        return cast("sqlite3.Row | None", row)

    @staticmethod
    def _same_version(
        left: EvidenceDocument, right: EvidenceDocument,
    ) -> bool:
        """重复采集可改变入库元数据，但不能改变版本身份或 PIT 时间。"""
        fields = (
            "source", "source_document_id", "content_hash", "published_at",
            "available_at", "revision_of",
        )
        return all(getattr(left, name) == getattr(right, name) for name in fields)

    @staticmethod
    def _revision_error(
        conn: sqlite3.Connection, document: EvidenceDocument,
    ) -> str:
        """校验修订链，禁止把同来源新内容伪装成无血缘的新文档。"""
        if document.revision_of is None:
            exists = conn.execute(
                """SELECT 1 FROM evidence_document
                WHERE source = ? AND source_document_id = ? LIMIT 1""",
                (document.source, document.source_document_id),
            ).fetchone()
            return "revision_of_required" if exists else ""

        parent = conn.execute(
            """SELECT source, source_document_id FROM evidence_document
            WHERE document_id = ?""",
            (document.revision_of,),
        ).fetchone()
        if parent is None:
            return "revision_parent_missing"
        if (
            parent["source"] != document.source
            or parent["source_document_id"] != document.source_document_id
        ):
            return "revision_series_mismatch"
        child = conn.execute(
            "SELECT 1 FROM evidence_document WHERE revision_of = ?",
            (document.revision_of,),
        ).fetchone()
        return "revision_parent_already_revised" if child else ""

    def _quarantine(
        self,
        document: EvidenceDocument,
        reasons: tuple[str, ...],
        *,
        conn: sqlite3.Connection | None = None,
    ) -> EvidenceWriteResult:
        """保存原始无效载荷及原因，重复隔离保持幂等。"""
        owned = conn is None
        connection = conn or self._connect()
        try:
            with connection:
                valid = connection.execute(
                    "SELECT 1 FROM evidence_document WHERE document_id = ?",
                    (document.document_id,),
                ).fetchone()
                if valid:
                    raise EvidenceConflictError(
                        f"正常证据与隔离证据标识冲突: {document.document_id}",
                    )
                payload = json.dumps(
                    document.to_dict(), ensure_ascii=False, sort_keys=True,
                )
                reasons_payload = json.dumps(reasons, ensure_ascii=False)
                existing = connection.execute(
                    """SELECT payload_json, reasons_json FROM evidence_quarantine
                    WHERE document_id = ?""",
                    (document.document_id,),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["payload_json"] != payload
                        or existing["reasons_json"] != reasons_payload
                    ):
                        raise EvidenceConflictError(
                            f"隔离证据标识已存在但载荷不同: {document.document_id}",
                        )
                else:
                    connection.execute(
                        """INSERT INTO evidence_quarantine (
                            document_id, payload_json, reasons_json
                        ) VALUES (?, ?, ?)""",
                        (document.document_id, payload, reasons_payload),
                    )
        finally:
            if owned:
                connection.close()
        return EvidenceWriteResult(
            status="quarantined",
            document_id=document.document_id,
            reasons=reasons,
        )

    def list_quarantined(self) -> tuple[QuarantinedEvidence, ...]:
        """返回全部隔离记录，正常证据查询不会读取此表。"""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT payload_json, reasons_json FROM evidence_quarantine
                ORDER BY document_id""",
            ).fetchall()
        return tuple(
            QuarantinedEvidence(
                document=EvidenceDocument.from_dict(
                    json.loads(row["payload_json"]),
                ),
                reasons=tuple(json.loads(row["reasons_json"])),
            )
            for row in rows
        )

    def get(self, document_id: str) -> EvidenceDocument | None:
        """按不可变文档标识读取一个确定版本。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM evidence_document WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return (
            EvidenceDocument.from_dict(json.loads(row["payload_json"]))
            if row is not None else None
        )

    def revisions(self, document_id: str) -> tuple[EvidenceDocument, ...]:
        """按从原始版本到指定版本的顺序返回完整修订链。"""
        documents: list[EvidenceDocument] = []
        current_id: str | None = document_id
        with self._connect() as conn:
            while current_id is not None:
                row = conn.execute(
                    """SELECT revision_of, payload_json FROM evidence_document
                    WHERE document_id = ?""",
                    (current_id,),
                ).fetchone()
                if row is None:
                    if current_id == document_id:
                        raise KeyError(f"未知证据文档: {document_id}")
                    raise EvidenceConflictError(
                        f"修订链存在缺失父版本: {current_id}",
                    )
                documents.append(
                    EvidenceDocument.from_dict(json.loads(row["payload_json"])),
                )
                current_id = row["revision_of"]
                if len(documents) > 1000:
                    raise EvidenceConflictError("修订链超过深度上限")
        documents.reverse()
        return tuple(documents)

    def latest(
        self,
        source: str,
        source_document_id: str,
        *,
        as_of: str,
    ) -> EvidenceDocument | None:
        """按 available_at 主排序返回当时可见的最新版本。

        这里刻意不继承通用 PITStore 的公告时间主排序；ingested_at 只作
        稳定次序，不参与时间补全，也不决定证据是否可见。
        """
        visible_at = _canonical_as_of(as_of)
        with self._connect() as conn:
            row = conn.execute(
                """SELECT payload_json FROM evidence_document
                WHERE source = ? AND source_document_id = ?
                  AND available_at <= ? AND published_at <= ?
                ORDER BY available_at DESC, published_at DESC,
                         ingested_at DESC, document_id DESC
                LIMIT 1""",
                (source, source_document_id, visible_at, visible_at),
            ).fetchone()
        return (
            EvidenceDocument.from_dict(json.loads(row["payload_json"]))
            if row is not None else None
        )

    def visible_documents(self, *, as_of: str) -> tuple[EvidenceDocument, ...]:
        """返回每个来源文档系列在指定时点的最新可见版本。"""
        visible_at = _canonical_as_of(as_of)
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT source, source_document_id, payload_json
                FROM evidence_document
                WHERE available_at <= ? AND published_at <= ?
                ORDER BY available_at DESC, published_at DESC,
                         ingested_at DESC, document_id DESC""",
                (visible_at, visible_at),
            ).fetchall()
        selected: dict[tuple[str, str], EvidenceDocument] = {}
        for row in rows:
            key = (row["source"], row["source_document_id"])
            if key not in selected:
                selected[key] = EvidenceDocument.from_dict(
                    json.loads(row["payload_json"]),
                )
        return tuple(
            sorted(selected.values(), key=lambda item: item.document_id),
        )

    def create_snapshot(
        self,
        *,
        as_of: str,
        source_watermarks: Mapping[str, str] | None = None,
        code_version: str = "",
    ) -> EvidenceBundle:
        """冻结当前可见版本；相同内容和水位重复创建保持幂等。"""
        visible_at = _canonical_as_of(as_of)
        documents = self.visible_documents(as_of=visible_at)
        watermarks = dict(source_watermarks or {})
        quality_summary = {
            "total": len(documents),
            "ok": sum(item.quality_status == "ok" for item in documents),
            "partial": sum(
                item.quality_status == "partial" for item in documents
            ),
        }
        hash_payload = json.dumps(
            {
                "as_of": visible_at,
                "documents": [
                    {
                        "document_id": item.document_id,
                        "content_hash": item.content_hash,
                    }
                    for item in documents
                ],
                "source_watermarks": dict(sorted(watermarks.items())),
                "code_version": code_version,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(hash_payload).hexdigest()
        bundle = EvidenceBundle(
            evidence_snapshot_id=f"EVS-{digest[:24]}",
            as_of=visible_at,
            document_ids=tuple(item.document_id for item in documents),
            content_hash=digest,
            source_watermarks=watermarks,
            quality_summary=quality_summary,
            code_version=code_version,
        )
        payload = json.dumps(
            bundle.to_dict(), ensure_ascii=False, sort_keys=True,
        )
        with self._connect() as conn:
            existing = conn.execute(
                """SELECT payload_json FROM evidence_snapshot
                WHERE evidence_snapshot_id = ?""",
                (bundle.evidence_snapshot_id,),
            ).fetchone()
            if existing is not None:
                if existing["payload_json"] != payload:
                    raise EvidenceConflictError(
                        "证据快照标识冲突: "
                        f"{bundle.evidence_snapshot_id}",
                    )
                return bundle
            conn.execute(
                """INSERT INTO evidence_snapshot (
                    evidence_snapshot_id, as_of, content_hash, payload_json
                ) VALUES (?, ?, ?, ?)""",
                (
                    bundle.evidence_snapshot_id,
                    bundle.as_of,
                    bundle.content_hash,
                    payload,
                ),
            )
        return bundle

    def get_snapshot(self, evidence_snapshot_id: str) -> EvidenceBundle | None:
        """按快照标识读取不可变证据清单。"""
        with self._connect() as conn:
            row = conn.execute(
                """SELECT payload_json FROM evidence_snapshot
                WHERE evidence_snapshot_id = ?""",
                (evidence_snapshot_id,),
            ).fetchone()
        return (
            EvidenceBundle.from_dict(json.loads(row["payload_json"]))
            if row is not None else None
        )
