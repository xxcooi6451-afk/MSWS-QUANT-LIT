"""产业链扩散型候选通道。"""
from __future__ import annotations

from typing import Any

from quant.theme.candidates.pool import normalize_candidate
from quant.theme.structure.theme_roles import ROLE_CHAIN_CORE, classify_stock_role

_CHAIN_REL = {"MAIN_BUSINESS", "BUSINESS", "SUPPLY_CHAIN"}


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _industry_evidence(
    stock: dict[str, Any],
    role: dict[str, Any],
    relation: str,
    is_core: bool,
    diffusion: bool,
    driven: bool,
    core_hit: bool,
) -> tuple[list[str], float, str]:
    evidence = []
    confidence = 0.5
    if relation:
        evidence.append(f"关系类型 {relation}")
        confidence += 0.1
    if is_core or role.get("stock_role") == ROLE_CHAIN_CORE:
        evidence.append("产业链核心")
        confidence += 0.12
    if diffusion:
        evidence.append("题材扩散响应")
        confidence += 0.1
    if driven:
        evidence.append("核心股带动")
        confidence += 0.08
    pct = _f(stock.get("pct_chg") or stock.get("change_pct"))
    if pct > 0:
        evidence.append(f"交易响应 {pct:.1f}%")
        confidence += 0.05
    status = "RESEARCH" if (is_core or relation == "MAIN_BUSINESS") else "WATCH"
    review = str(stock.get("review_status") or "").upper()
    if review in ("DRAFT", "PENDING_REVIEW", "") and relation == "AI_CANDIDATE":
        status = "DATA_EXCEPTION"
        evidence.append("AI 候选未审核，不得正式认定")
        confidence = min(confidence, 0.35)
    elif review and review not in ("APPROVED", "") and relation in _CHAIN_REL:
        status = "CONDITION_PENDING"
        evidence.append(f"关系审核态 {review}")
    if core_hit:
        evidence.append("命中已知核心代码集")
        confidence += 0.05
    return evidence, confidence, status


def _industry_relation(stock: dict[str, Any]) -> tuple[str, bool, bool, bool, bool]:
    relation = str(stock.get("relation_type") or "").upper()
    is_core = bool(stock.get("is_chain_core") or stock.get("chain_core"))
    diffusion = bool(stock.get("diffusion") or stock.get("chain_diffusion"))
    driven = bool(stock.get("driven_by_core") or stock.get("core_driven"))
    eligible = relation in _CHAIN_REL or is_core or diffusion or driven
    return relation, is_core, diffusion, driven, eligible


def discover_industry_chain_candidates(
    stocks: list[dict[str, Any]] | None,
    *,
    theme_id: str = "",
    theme_name: str = "",
    asof: str | None = None,
    core_codes: set[str] | None = None,
) -> list[dict[str, Any]]:
    """依赖业务/供应链关系或扩散响应标记；纯概念跟风不进本通道。"""
    core_codes = {c[-6:] for c in (core_codes or set()) if c}
    out: list[dict[str, Any]] = []
    for s in stocks or []:
        rel, is_core, diffusion, driven, eligible = _industry_relation(s)
        if not eligible:
            continue
        role = classify_stock_role(s)
        code = "".join(c for c in str(s.get("code") or s.get("stock_code") or "") if c.isdigit())[-6:]
        evidence, conf, status = _industry_evidence(
            s, role, rel, is_core, diffusion, driven, bool(core_codes and code in core_codes)
        )

        out.append(
            normalize_candidate(
                {
                    "stock_code": role.get("stock_code") or code,
                    "stock_name": role.get("stock_name") or s.get("name"),
                    "theme_id": theme_id,
                    "theme_name": theme_name,
                    "stock_role": role.get("stock_role"),
                    "candidate_status": status,
                    "entry_condition": "核心带动且业务关系有效",
                    "confirmation_condition": "扩散持续且资金响应",
                    "invalidation_condition": "仅主题炒作无业务验证或核心失速",
                    "confidence": round(min(0.9, conf), 3),
                    "supporting_evidence": evidence,
                    "raw": {"channel": "INDUSTRY_CHAIN", "relation_type": rel},
                },
                channel="INDUSTRY_CHAIN",
                asof=asof,
            )
        )
    out.sort(key=lambda x: -(x.get("confidence") or 0))
    return out
