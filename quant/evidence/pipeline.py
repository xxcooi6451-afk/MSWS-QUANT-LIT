"""证据入库前的确定性质量校验，不包含网络或文本智能。"""
from __future__ import annotations

import re
from dataclasses import replace

from .models import EvidenceDocument, canonical_timestamp

_EMPTY_CONTENT_SHA256 = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)


def validate_document(document: EvidenceDocument) -> tuple[str, ...]:
    """返回隔离原因；不得通过当前时间或其他时间字段修补证据。"""
    reasons: list[str] = []
    reasons.extend([
        f"missing_{name}"
        for name in (
            "document_id", "source", "source_document_id", "source_url",
            "title", "raw_content_uri", "content_hash", "parser_version",
            "license", "source_authority",
        )
        if not str(getattr(document, name) or "").strip()
    ])

    if document.content_hash and not re.fullmatch(
        r"[0-9a-f]{64}", document.content_hash,
    ):
        reasons.append("invalid_content_hash")
    if document.content_hash == _EMPTY_CONTENT_SHA256:
        reasons.append("empty_content")
    if not any(str(entity).strip() for entity in document.entities):
        reasons.append("missing_entities")
    if document.quality_status not in ("ok", "partial"):
        reasons.append("declared_quarantined")

    timestamps: dict[str, str] = {}
    for name in ("published_at", "available_at", "ingested_at"):
        raw = getattr(document, name)
        if not str(raw or "").strip():
            reasons.append(f"missing_{name}")
            continue
        try:
            timestamps[name] = canonical_timestamp(raw)
        except (TypeError, ValueError):
            reasons.append(f"invalid_{name}")

    if document.first_seen_at:
        try:
            timestamps["first_seen_at"] = canonical_timestamp(
                document.first_seen_at,
            )
        except (TypeError, ValueError):
            reasons.append("invalid_first_seen_at")

    published = timestamps.get("published_at")
    available = timestamps.get("available_at")
    ingested = timestamps.get("ingested_at")
    first_seen = timestamps.get("first_seen_at")
    if published and ingested and published > ingested:
        reasons.append("published_at_after_ingested_at")
    if published and available and available < published:
        reasons.append("available_at_before_published_at")
    if available and ingested and available > ingested:
        reasons.append("available_at_after_ingested_at")
    if first_seen and ingested and first_seen > ingested:
        reasons.append("first_seen_at_after_ingested_at")

    return tuple(dict.fromkeys(reasons))


def disclose_optional_gaps(document: EvidenceDocument) -> EvidenceDocument:
    """保留历史首次抓取未知的事实，不伪造 first_seen_at。"""
    if document.first_seen_at:
        return document
    flags = tuple(dict.fromkeys((*document.quality_flags, "first_seen_unknown")))
    return replace(document, quality_status="partial", quality_flags=flags)
