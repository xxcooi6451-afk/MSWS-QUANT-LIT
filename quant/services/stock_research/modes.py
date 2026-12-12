"""研究模式：quick / standard / deep。"""
from __future__ import annotations

from typing import Any, Final

RESEARCH_MODES: Final[frozenset[str]] = frozenset({"quick", "standard", "deep"})
DEFAULT_MODE = "standard"


def normalize_mode(raw: str | None) -> str:
    s = str(raw or "").strip().lower()
    if s in RESEARCH_MODES:
        return s
    if s in ("", "default", "std"):
        return DEFAULT_MODE
    raise ValueError(f"invalid research mode: {raw!r}")


def mode_policy(mode: str) -> dict[str, Any]:
    """返回模式策略：是否 LLM、是否落盘假说、辩论轮次、是否深研增强。"""
    m = normalize_mode(mode)
    if m == "quick":
        return {
            "mode": m,
            "allow_llm": False,
            "debate_rounds": 0,
            "merge_main_force": True,
            "merge_valuation": True,
            "merge_quant_ml": True,
            "persist_hypothesis": False,
            "deep_conflict_pass": False,
            "citation_gate": False,
            "llm_budget": 0,
        }
    if m == "deep":
        return {
            "mode": m,
            "allow_llm": True,  # 仍需调用方显式传 router
            "debate_rounds": 1,
            "merge_main_force": True,
            "merge_valuation": True,
            "merge_quant_ml": True,
            "persist_hypothesis": True,
            "deep_conflict_pass": True,
            "citation_gate": True,
            "llm_budget": 3,
        }
    return {
        "mode": "standard",
        "allow_llm": True,
        "debate_rounds": 0,  # 无 router 时仍为 0；有 router 由引擎决定
        "merge_main_force": True,
        "merge_valuation": True,
        "merge_quant_ml": True,
        "persist_hypothesis": True,
        "deep_conflict_pass": False,
        "citation_gate": False,
        "llm_budget": 3,
    }


__all__ = ["DEFAULT_MODE", "RESEARCH_MODES", "mode_policy", "normalize_mode"]
