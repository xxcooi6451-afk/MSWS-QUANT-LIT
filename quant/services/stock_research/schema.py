"""SIRE 角色/跳过/冲突 Schema（精简版，浪 2）。"""
from __future__ import annotations

from typing import Any, Final

SKIP_REASONS: Final[frozenset[str]] = frozenset({
    "NOT_RELEVANT",
    "DATA_UNAVAILABLE",
    "DATA_STALE",
    "LOW_PRIORITY",
    "BUDGET_LIMIT",
    "DUPLICATE_TASK",
    "EXECUTION_FAILED",
    "MANUAL_DISABLED",
    "NOT_APPLICABLE",
})

CONFLICT_TYPES: Final[frozenset[str]] = frozenset({
    "data_source",
    "time",
    "definition",
    "fact",
    "opinion",
    "model",
})

HYPOTHESIS_STATUSES: Final[frozenset[str]] = frozenset({
    "PENDING",
    "PARTIALLY_SUPPORTED",
    "SUPPORTED",
    "INVALIDATED",
    "EXPIRED",
    "INCONCLUSIVE",
})

# 角色域 → 现有分析师 / 适配器
ROLE_DOMAINS: Final[dict[str, str]] = {
    "market": "技术交易",
    "fundamentals": "基本面",
    "macro": "宏观/行业",
    "news": "事件/新闻",
    "risk": "反方风险",
    "main_force": "主力资金",
    "valuation": "估值",
    "quant_ml": "量化/ML",
}

RULE_VERSION = "sire_schema_v2"
LLM_BUDGET_STANDARD = 3  # 标准模式 LLM 调用硬顶


def normalize_skip_reason(raw: str | None, *, default: str = "NOT_APPLICABLE") -> str:
    s = str(raw or "").strip().upper()
    if s in SKIP_REASONS:
        return s
    return default if default in SKIP_REASONS else "NOT_APPLICABLE"


def empty_role_output(role: str, *, status: str = "SKIPPED") -> dict[str, Any]:
    return {
        "role": role,
        "domain": ROLE_DOMAINS.get(role, role),
        "assigned_questions": [],
        "answered_questions": [],
        "core_conclusion": "",
        "stance": "not_ready",
        "supporting_evidence_ids": [],
        "opposing_evidence_ids": [],
        "invalidation_conditions": [],
        "data_gaps": [],
        "uncertainty": [],
        "execution_status": status,
        "schema_version": RULE_VERSION,
    }


def validate_role_citations(
    role_out: dict[str, Any],
    *,
    require_support: bool = True,
) -> str:
    """无引用关键数字 → PARTIAL；通过返回 COMPLETED。"""
    status = str(role_out.get("execution_status") or "")
    if status in ("SKIPPED", "FAILED"):
        return status
    support = list(role_out.get("supporting_evidence_ids") or [])
    if require_support and not support and role_out.get("stance") not in (
        "not_ready", None, "",
    ):
        return "PARTIAL"
    # ACTIVATED / ok / 空 → 引用校验通过后升为 COMPLETED
    if status in ("", "ok", "COMPLETED", "PARTIAL", "ACTIVATED"):
        return "COMPLETED"
    return status


__all__ = [
    "CONFLICT_TYPES",
    "HYPOTHESIS_STATUSES",
    "LLM_BUDGET_STANDARD",
    "ROLE_DOMAINS",
    "RULE_VERSION",
    "SKIP_REASONS",
    "empty_role_output",
    "normalize_skip_reason",
    "validate_role_citations",
]
