"""不可变证据文档、证据快照与历史时点存储。"""

from .context import EvidenceResearchContext, build_research_context
from .models import (
    EvidenceBundle,
    EvidenceDocument,
    EvidenceWriteResult,
    QuarantinedEvidence,
)
from .store import EvidenceConflictError, EvidenceStore

__all__ = [
    "EvidenceBundle",
    "EvidenceConflictError",
    "EvidenceDocument",
    "EvidenceResearchContext",
    "EvidenceStore",
    "EvidenceWriteResult",
    "QuarantinedEvidence",
    "build_research_context",
]
