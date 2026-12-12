"""证据文档写入、修订和隔离契约。"""
from __future__ import annotations

import sqlite3
from dataclasses import FrozenInstanceError

import pytest

from quant.db import connect
from quant.evidence import EvidenceConflictError, EvidenceDocument, EvidenceStore


def _document(**overrides) -> EvidenceDocument:
    values = {
        "document_id": "doc-v1",
        "source": "cninfo",
        "source_document_id": "announcement-1",
        "source_url": "https://example.test/announcement-1",
        "title": "第一季度报告",
        "raw_content_uri": "evidence/raw/announcement-1.pdf",
        "normalized_content_uri": "evidence/text/announcement-1.txt",
        "content_hash": "a" * 64,
        "simhash": "0123456789abcdef",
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
        "industries": ("白酒",),
        "themes": ("消费",),
        "event_types": ("定期报告",),
        "quality_status": "ok",
        "quality_flags": (),
    }
    values.update(overrides)
    return EvidenceDocument(**values)


def test_document_ingest_is_immutable_and_idempotent(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    document = _document()

    first = store.ingest(document)
    duplicate = store.ingest(document)
    loaded = store.get(document.document_id)

    assert first.status == "stored"
    assert duplicate.status == "duplicate"
    assert duplicate.document_id == first.document_id == document.document_id
    assert loaded is not None
    assert loaded.raw_content_uri == "evidence/raw/announcement-1.pdf"
    assert loaded.content_hash == "a" * 64
    assert loaded.license == "public-announcement"
    assert loaded.entities == ("600519",)
    assert loaded.quality_status == "ok"
    with pytest.raises(FrozenInstanceError):
        document.title = "被修改的标题"


def test_repeat_collection_deduplicates_by_stable_version_identity(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    store.ingest(_document())
    collected_again = _document(
        document_id="client-generated-another-id",
        first_seen_at="2026-01-10T10:00:00+08:00",
        ingested_at="2026-01-10T10:01:00+08:00",
    )

    result = store.ingest(collected_again)

    assert result.status == "duplicate"
    assert result.document_id == "doc-v1"
    assert store.get("client-generated-another-id") is None
    assert len(store.revisions("doc-v1")) == 1


def test_same_document_id_cannot_overwrite_different_content(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    store.ingest(_document())

    with pytest.raises(EvidenceConflictError):
        store.ingest(_document(content_hash="b" * 64))


def test_revision_chain_and_point_in_time_latest(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    original = _document()
    revision = _document(
        document_id="doc-v2",
        title="第一季度报告（修订版）",
        content_hash="b" * 64,
        published_at="2026-01-11T09:00:00+08:00",
        first_seen_at="2026-01-11T09:05:00+08:00",
        available_at="2026-01-11T09:05:00+08:00",
        ingested_at="2026-01-11T09:06:00+08:00",
        revision_of="doc-v1",
    )
    store.ingest(original)

    result = store.ingest(revision)
    chain = store.revisions("doc-v2")
    before_revision = store.latest(
        "cninfo", "announcement-1", as_of="2026-01-10T10:00:00+08:00",
    )
    after_revision = store.latest(
        "cninfo", "announcement-1", as_of="2026-01-12T10:00:00+08:00",
    )

    assert result.status == "stored"
    assert [item.document_id for item in chain] == ["doc-v1", "doc-v2"]
    assert before_revision is not None
    assert before_revision.document_id == "doc-v1"
    assert after_revision is not None
    assert after_revision.document_id == "doc-v2"


def test_new_content_without_revision_parent_is_quarantined(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    store.ingest(_document())

    result = store.ingest(_document(
        document_id="doc-v2",
        content_hash="b" * 64,
    ))

    assert result.status == "quarantined"
    assert result.reasons == ("revision_of_required",)
    assert store.get("doc-v2") is None


def test_revision_parent_must_already_exist(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")

    result = store.ingest(_document(
        document_id="doc-v2",
        content_hash="b" * 64,
        revision_of="missing-parent",
    ))

    assert result.status == "quarantined"
    assert result.reasons == ("revision_parent_missing",)
    assert store.get("doc-v2") is None


def test_unknown_first_seen_is_disclosed_without_time_fallback(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")

    result = store.ingest(_document(first_seen_at=""))
    loaded = store.get("doc-v1")

    assert result.status == "stored"
    assert loaded is not None
    assert loaded.first_seen_at == ""
    assert loaded.quality_status == "partial"
    assert "first_seen_unknown" in loaded.quality_flags


def test_missing_available_time_is_quarantined_without_fallback(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    document = _document(available_at="")

    first = store.ingest(document)
    duplicate = store.ingest(document)
    quarantined = store.list_quarantined()

    assert first.status == "quarantined"
    assert "missing_available_at" in first.reasons
    assert duplicate.status == "quarantined"
    assert store.get(document.document_id) is None
    assert len(quarantined) == 1
    assert quarantined[0].document.available_at == ""
    assert quarantined[0].document.ingested_at == document.ingested_at
    assert "missing_available_at" in quarantined[0].reasons


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"published_at": ""}, "missing_published_at"),
        ({"ingested_at": ""}, "missing_ingested_at"),
        ({"raw_content_uri": ""}, "missing_raw_content_uri"),
        ({"entities": ()}, "missing_entities"),
        (
            {"published_at": "2026-01-12T09:00:00+08:00"},
            "published_at_after_ingested_at",
        ),
        (
            {"available_at": "2026-01-12T09:00:00+08:00"},
            "available_at_after_ingested_at",
        ),
        (
            {"published_at": "2026-01-10T09:00:00"},
            "invalid_published_at",
        ),
    ],
)
def test_unusable_evidence_is_quarantined(tmp_path, override, reason):
    store = EvidenceStore(tmp_path / "evidence.db")

    result = store.ingest(_document(**override))

    assert result.status == "quarantined"
    assert reason in result.reasons
    assert store.get(result.document_id) is None


def test_all_evidence_tables_are_append_only(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    store.ingest(_document())
    store.ingest(_document(document_id="invalid-doc", available_at=""))
    store.create_snapshot(as_of="2026-01-11T09:00:00+08:00")
    connection = connect(store.db_path)
    statements = (
        "UPDATE evidence_document SET payload_json = '{}'",
        "DELETE FROM evidence_document",
        "UPDATE evidence_quarantine SET reasons_json = '[]'",
        "DELETE FROM evidence_quarantine",
        "UPDATE evidence_snapshot SET payload_json = '{}'",
        "DELETE FROM evidence_snapshot",
    )
    try:
        for statement in statements:
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                connection.execute(statement)
    finally:
        connection.close()
