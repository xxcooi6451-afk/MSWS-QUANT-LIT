"""Base interfaces for research analyst roles.

Each analyst specializes in one dimension (technical, fundamental, news,
macro, risk) and produces a structured ``AnalystReport``. The ResearchEngine
orchestrates multiple analysts, runs debate rounds, and delegates final
synthesis to the ResearchManager.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..llm_router import LLMRouter


@dataclass(frozen=True)
class ResearchContext:
    """Read-only context passed to every analyst."""

    symbol: str
    market: str = "A"
    depth: str = "standard"
    # Populated by Phase 2 data providers
    bars: list[dict[str, Any]] = field(default_factory=list)
    news: list[dict[str, Any]] = field(default_factory=list)
    fundamentals: dict[str, Any] = field(default_factory=dict)
    macro: dict[str, Any] = field(default_factory=dict)
    factor_values: dict[str, Any] = field(default_factory=dict)
    data_quality: dict[str, dict[str, Any]] = field(default_factory=dict)
    # 题材结构上下文 + 研究身份（D1）
    theme_ctx: dict[str, Any] = field(default_factory=dict)
    case: dict[str, Any] = field(default_factory=dict)

    def usable_evidence(self) -> tuple[str, ...]:
        """返回存在载荷且质量可用的证据来源。"""
        payloads = {
            "bars": self.bars,
            "news": self.news,
            "fundamentals": self.fundamentals,
            "macro": self.macro,
            "factors": self.factor_values,
        }
        return tuple(
            name
            for name, payload in payloads.items()
            if payload and self.data_quality.get(name, {}).get("status", "ok") == "ok"
        )


@dataclass
class AnalystReport:
    """Structured output from one analyst."""

    role: str
    summary: str
    confidence: float  # 0.0 ~ 1.0
    signals: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    # Filled during debate rounds
    challenges: list[str] = field(default_factory=list)
    revisions: list[str] = field(default_factory=list)


class BaseAnalyst(ABC):
    """Abstract base for all research analyst roles."""

    role: str = "base"
    description: str = "Base analyst"

    def __init__(self, llm_router: LLMRouter | None = None) -> None:
        self._llm_router = llm_router

    @abstractmethod
    def system_prompt(self) -> str:
        """Return the system prompt for this role."""

    @abstractmethod
    def analyze(self, context: ResearchContext) -> AnalystReport:
        """Run analysis on the given context and return a structured report."""

    def analyze_with_llm(self, context: ResearchContext) -> AnalystReport:
        """Run rule-based analysis, then optionally enhance with LLM.

        Rules always execute first (deterministic, auditable). If an LLM
        router is configured, the rule-based report is sent to the LLM
        for interpretive enhancement. Rule-based signals and risks are
        preserved unchanged; the LLM adds narrative depth.
        """
        report = self.analyze(context)
        if self._llm_router is None:
            return report

        try:
            prompt = self._build_llm_prompt(report, context)
            enhancement = self._llm_router.call(
                self.role,
                [
                    {"role": "system", "content": self.system_prompt()},
                    {"role": "user", "content": prompt},
                ],
            )
            if enhancement and len(enhancement.strip()) > 10:
                report.summary = (
                    f"{report.summary}\n【补充】{enhancement.strip()[:600]}"
                )
                report.data["llm_enhanced"] = True
        except Exception:
            # LLM enhancement is optional; never block the pipeline
            pass
        return report

    def _build_llm_prompt(self, report: AnalystReport, context: ResearchContext) -> str:
        """Build a domain-specific prompt for LLM interpretation."""
        return (
            f"标的: {context.symbol}\n"
            f"规则摘要: {report.summary}\n"
            f"信号: {report.signals}\n"
            f"风险: {report.risks}\n"
            f"数据: {report.data}\n\n"
            f"请用中文给出 2–3 句解读，说明对投资结论的含义，"
            "并指出规则信号可能遗漏的细节。"
        )

    def challenge(self, _other: AnalystReport) -> list[str]:
        """Optionally challenge another analyst's conclusions."""
        return []

    def revise(self, _challenges: list[str]) -> AnalystReport | None:
        """Optionally revise own report after receiving challenges."""
        return None
