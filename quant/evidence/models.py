"""证据领域的不可变数据模型与时间规范。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Literal


@dataclass(frozen=True)
class EvidenceDocument:
    """一份原始证据及其来源、时间、实体和质量元数据。"""

    document_id: str
    source: str
    source_document_id: str
    source_url: str
    title: str
    raw_content_uri: str
    content_hash: str
    published_at: str
    available_at: str
    ingested_at: str
    entities: tuple[str, ...]
    normalized_content_uri: str = ""
    simhash: str = ""
    first_seen_at: str = ""
    revision_of: str | None = None
    parser_version: str = ""
    license: str = ""
    source_authority: str = ""
    symbols: tuple[str, ...] = ()
    industries: tuple[str, ...] = ()
    themes: tuple[str, ...] = ()
    event_types: tuple[str, ...] = ()
    quality_status: str = "ok"
    quality_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """转换为可序列化字典，不把数据库行作为领域模型泄漏。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceDocument:
        """从持久化字典恢复元组字段。"""
        values = dict(payload)
        for name in (
            "entities", "symbols", "industries", "themes", "event_types",
            "quality_flags",
        ):
            values[name] = tuple(values.get(name) or ())
        return cls(**values)


@dataclass(frozen=True)
class EvidenceWriteResult:
    """一次证据写入的可见结果。"""

    status: Literal["stored", "duplicate", "quarantined"]
    document_id: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuarantinedEvidence:
    """被隔离的原始文档及确定性原因。"""

    document: EvidenceDocument
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceBundle:
    """某一研究时点可见证据集合的不可变内容寻址快照。"""

    evidence_snapshot_id: str
    as_of: str
    document_ids: tuple[str, ...]
    content_hash: str
    source_watermarks: Mapping[str, str]
    quality_summary: Mapping[str, int]
    code_version: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_watermarks", MappingProxyType(
                dict(self.source_watermarks),
            ),
        )
        object.__setattr__(
            self, "quality_summary", MappingProxyType(
                dict(self.quality_summary),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_snapshot_id": self.evidence_snapshot_id,
            "as_of": self.as_of,
            "document_ids": list(self.document_ids),
            "content_hash": self.content_hash,
            "source_watermarks": dict(self.source_watermarks),
            "quality_summary": dict(self.quality_summary),
            "code_version": self.code_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceBundle:
        values = dict(payload)
        values["document_ids"] = tuple(values.get("document_ids") or ())
        return cls(**values)


def canonical_timestamp(value: str) -> str:
    """把带时区的 ISO 时间统一为 UTC，拒绝猜测朴素时间的时区。"""
    raw = str(value or "").strip()
    if not raw:
        return ""
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("证据时间必须显式携带时区")
    return parsed.astimezone(UTC).isoformat(timespec="microseconds")


def normalize_document_times(document: EvidenceDocument) -> EvidenceDocument:
    """返回时间规范化的副本，不修改调用方的不可变文档。"""
    return replace(
        document,
        published_at=canonical_timestamp(document.published_at),
        first_seen_at=canonical_timestamp(document.first_seen_at),
        available_at=canonical_timestamp(document.available_at),
        ingested_at=canonical_timestamp(document.ingested_at),
    )
