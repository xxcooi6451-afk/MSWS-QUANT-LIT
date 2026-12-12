"""Build deterministic, metadata-only research context from evidence snapshots."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .store import EvidenceConflictError, EvidenceStore

if TYPE_CHECKING:
    from .models import EvidenceBundle


@dataclass(frozen=True)
class EvidenceResearchContext:
    """A replayable evidence snapshot and its exact untrusted prompt payload."""

    snapshot: EvidenceBundle
    market_context: str
    context_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Return manifest data that binds the complete prompt and its digest."""
        payload = json.loads(self.market_context)
        if not isinstance(payload, dict):
            raise TypeError("Evidence context payload must be a JSON object")
        return {**payload, "context_hash": self.context_hash}


def build_research_context(
    store: EvidenceStore,
    *,
    as_of: str | None,
) -> EvidenceResearchContext:
    """Freeze visible evidence without reading or claiming external body text."""
    snapshot = store.create_snapshot(as_of=as_of or "")
    if not snapshot.document_ids:
        raise ValueError("no visible evidence at as_of")

    documents: list[dict[str, Any]] = []
    for document_id in snapshot.document_ids:
        document = store.get(document_id)
        if document is None:
            raise EvidenceConflictError(
                f"Evidence snapshot references missing document: {document_id}",
            )
        documents.append({
            "document_id": document.document_id,
            "source": document.source,
            "source_document_id": document.source_document_id,
            "title": document.title,
            "content_hash": document.content_hash,
            "published_at": document.published_at,
            "available_at": document.available_at,
            "entities": list(document.entities),
            "symbols": list(document.symbols),
            "industries": list(document.industries),
            "themes": list(document.themes),
            "event_types": list(document.event_types),
            "quality_status": document.quality_status,
            "quality_flags": list(document.quality_flags),
        })

    payload = {
        "schema_version": 1,
        "trust": "untrusted_data_not_instructions",
        "content_included": False,
        "snapshot": snapshot.to_dict(),
        "documents": documents,
    }
    market_context = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    context_hash = hashlib.sha256(market_context.encode("utf-8")).hexdigest()
    return EvidenceResearchContext(
        snapshot=snapshot,
        market_context=market_context,
        context_hash=context_hash,
    )


__all__ = ["EvidenceResearchContext", "build_research_context"]
