"""证据快照与历史时点回放契约。"""
from __future__ import annotations

import json

import pytest

from quant.evidence import EvidenceDocument, EvidenceStore
from quant.store.pit_store import PITRecord, PITStore


def _document(**overrides) -> EvidenceDocument:
    values = {
        "document_id": "doc-v1",
        "source": "cninfo",
        "source_document_id": "announcement-1",
        "source_url": "https://example.test/announcement-1",
        "title": "公告",
        "raw_content_uri": "evidence/raw/announcement-1.pdf",
        "content_hash": "a" * 64,
        "published_at": "2026-01-10T09:00:00+08:00",
        "first_seen_at": "2026-01-10T09:05:00+08:00",
        "available_at": "2026-01-10T09:05:00+08:00",
        "ingested_at": "2026-01-10T09:06:00+08:00",
        "revision_of": None,
        "parser_version": "1.0.0",
        "license": "public-announcement",
        "source_authority": "official",
        "entities": ("600519",),
        "symbols": ("600519",),
        "quality_status": "ok",
    }
    values.update(overrides)
    return EvidenceDocument(**values)


def test_snapshot_replays_only_versions_visible_at_as_of(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    store.ingest(_document())
    store.ingest(_document(
        document_id="doc-v2",
        content_hash="b" * 64,
        published_at="2026-01-20T09:00:00+08:00",
        first_seen_at="2026-01-20T09:05:00+08:00",
        available_at="2026-01-20T09:05:00+08:00",
        ingested_at="2026-01-20T09:06:00+08:00",
        revision_of="doc-v1",
    ))

    before = store.create_snapshot(
        as_of="2026-01-15T12:00:00+08:00",
        source_watermarks={"cninfo": "2026-01-15T12:00:00+08:00"},
        code_version="test-v1",
    )
    before_duplicate = store.create_snapshot(
        as_of="2026-01-15T12:00:00+08:00",
        source_watermarks={"cninfo": "2026-01-15T12:00:00+08:00"},
        code_version="test-v1",
    )
    after = store.create_snapshot(
        as_of="2026-01-25T12:00:00+08:00", code_version="test-v1",
    )

    assert before.document_ids == ("doc-v1",)
    assert after.document_ids == ("doc-v2",)
    assert before_duplicate.evidence_snapshot_id == before.evidence_snapshot_id
    assert before.evidence_snapshot_id.startswith("EVS-")
    assert len(before.content_hash) == 64
    assert before.quality_summary == {"total": 1, "ok": 1, "partial": 0}
    assert store.get_snapshot(before.evidence_snapshot_id) == before


def test_available_time_primary_order_differs_from_general_pit_store(tmp_path):
    """错位版本必须遵循 IFC 的 available_time 主排序。"""
    store = EvidenceStore(tmp_path / "evidence.db")
    original = _document(
        available_at="2026-01-12T09:05:00+08:00",
        ingested_at="2026-01-12T09:06:00+08:00",
    )
    revision = _document(
        document_id="doc-v2",
        content_hash="b" * 64,
        published_at="2026-01-11T09:00:00+08:00",
        first_seen_at="2026-01-11T09:05:00+08:00",
        available_at="2026-01-11T09:05:00+08:00",
        ingested_at="2026-01-11T09:06:00+08:00",
        revision_of="doc-v1",
    )
    store.ingest(original)
    store.ingest(revision)

    before_original_is_available = store.latest(
        "cninfo", "announcement-1", as_of="2026-01-11T10:00:00+08:00",
    )
    evidence_latest = store.latest(
        "cninfo", "announcement-1", as_of="2026-01-13T10:00:00+08:00",
    )

    general = PITStore(str(tmp_path / "general-pit.db"))
    for version, document in enumerate((original, revision), start=1):
        general.insert(PITRecord(
            record_id=document.document_id,
            entity_id="cninfo:announcement-1",
            observation_time="announcement-1",
            announcement_time=document.published_at,
            available_time=document.available_at,
            ingestion_time=document.ingested_at,
            value_json=json.dumps({"document_id": document.document_id}),
            version=version,
            supersedes=document.revision_of,
            source_id=document.source,
        ))
    general_latest = general.query(
        "cninfo:announcement-1",
        "announcement-1",
        "2026-01-13T10:00:00+08:00",
    )

    assert before_original_is_available is not None
    assert before_original_is_available.document_id == "doc-v2"
    assert evidence_latest is not None
    assert evidence_latest.document_id == "doc-v1"
    assert general_latest is not None
    assert general_latest.record_id == "doc-v2"


def test_pit_views_reject_missing_as_of(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")

    with pytest.raises(ValueError, match="as_of"):
        store.latest("cninfo", "announcement-1", as_of="")
    with pytest.raises(ValueError, match="as_of"):
        store.visible_documents(as_of="")
    with pytest.raises(ValueError, match="as_of"):
        store.create_snapshot(as_of="")
