"""Research engine: orchestrates multi-analyst collaboration with track synthesis."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .roles.base import AnalystReport, BaseAnalyst, ResearchContext
from .tracks import build_tracks, manager_synthesis

if TYPE_CHECKING:
    from .llm_router import LLMRouter

logger = logging.getLogger(__name__)


@dataclass
class DebateResult:
    """Outcome of a debate round."""

    round_number: int
    challenges_raised: list[str] = field(default_factory=list)
    revisions_made: list[str] = field(default_factory=list)
    consensus_points: list[str] = field(default_factory=list)
    disagreement_points: list[str] = field(default_factory=list)


@dataclass
class ResearchReport:
    """Final synthesized research report."""

    symbol: str
    analyst_reports: list[AnalystReport] = field(default_factory=list)
    debate_history: list[DebateResult] = field(default_factory=list)
    synthesis: dict[str, Any] = field(default_factory=dict)
    recommendation: str = ""
    confidence: float = 0.0
    status: str = "ready"
    data_quality: dict[str, dict[str, Any]] = field(default_factory=dict)
    case: dict[str, Any] = field(default_factory=dict)
    tracks: dict[str, Any] = field(default_factory=dict)
    hypothesis: dict[str, Any] = field(default_factory=dict)
    strategy_playbook: dict[str, Any] = field(default_factory=dict)


class ResearchEngine:
    """Orchestrates multi-analyst research with track-based manager synthesis."""

    def __init__(
        self,
        analysts: list[BaseAnalyst],
        debate_rounds: int = 2,
        llm_router: LLMRouter | None = None,
    ) -> None:
        self.analysts = analysts
        self.debate_rounds = max(0, debate_rounds)
        self.llm_router = llm_router

    def research(self, context: ResearchContext) -> ResearchReport:
        """Run full research pipeline: analysis + debate + track synthesis."""
        available_evidence = context.usable_evidence()
        case = dict(context.case or {})
        if not available_evidence:
            return ResearchReport(
                symbol=context.symbol,
                synthesis={
                    "status": "insufficient_evidence",
                    "recommendation": "not_ready",
                    "reason": "insufficient_evidence",
                    "available_evidence": [],
                },
                recommendation="not_ready",
                confidence=0.0,
                status="insufficient_evidence",
                data_quality=dict(context.data_quality),
                case=case,
            )

        logger.info(
            "[research] starting for %s case=%s role=%s with %d analysts",
            context.symbol,
            case.get("case_type"),
            case.get("structure_role"),
            len(self.analysts),
        )

        reports = self._run_analysis(context)
        logger.info("[research] %d analysts completed initial analysis", len(reports))

        debate_history: list[DebateResult] = []
        for round_num in range(self.debate_rounds):
            result = self._run_debate_round(reports, round_num)
            debate_history.append(result)
            logger.info(
                "[research] debate round %d: %d challenges, %d revisions",
                round_num, len(result.challenges_raised),
                len(result.revisions_made),
            )

        synthesis = self._synthesize(
            reports, debate_history,
            case=case,
            theme_ctx=dict(context.theme_ctx or {}),
            symbol=context.symbol,
            data_quality=dict(context.data_quality or {}),
        )
        tracks = synthesis.get("tracks") or {}
        hypothesis = synthesis.get("hypothesis") or {}
        playbook = synthesis.get("strategy_playbook") or {}
        recommendation = synthesis.get("recommendation", "")
        # conflict 对前端仍是可交易警示，不视为 insufficient
        status = "ready"
        if recommendation == "not_ready":
            status = "insufficient_evidence"

        return ResearchReport(
            symbol=context.symbol,
            analyst_reports=reports,
            debate_history=debate_history,
            synthesis=synthesis,
            recommendation=recommendation,
            confidence=float(synthesis.get("confidence") or 0.0),
            status=status,
            data_quality=dict(context.data_quality),
            case=case,
            tracks=tracks,
            hypothesis=hypothesis,
            strategy_playbook=playbook,
        )

    def _run_analysis(self, context: ResearchContext) -> list[AnalystReport]:
        """Run all analysts, using LLM enhancement when available."""
        reports: list[AnalystReport] = []
        for analyst in self.analysts:
            try:
                if self.llm_router and hasattr(analyst, "analyze_with_llm"):
                    report = analyst.analyze_with_llm(context)
                else:
                    report = analyst.analyze(context)
                reports.append(report)
                logger.info(
                    "[research] %s completed: %s",
                    analyst.role, (report.summary or "")[:80],
                )
            except Exception as exc:
                logger.warning("[research] %s failed: %s", analyst.role, exc)
                reports.append(AnalystReport(
                    role=analyst.role,
                    summary=f"Analysis failed: {exc}",
                    confidence=0.0,
                    risks=["analyst_error"],
                ))
        return reports

    def _run_debate_round(
        self,
        reports: list[AnalystReport],
        round_number: int,
    ) -> DebateResult:
        """One debate round: analysts challenge and revise each other."""
        challenges_raised: list[str] = []
        revisions_made: list[str] = []

        for analyst in self.analysts:
            for other_report in reports:
                if other_report.role == analyst.role:
                    continue
                challenges = analyst.challenge(other_report)
                if challenges:
                    challenges_raised.extend(challenges)
                    other_report.challenges.extend(challenges)

            revised = analyst.revise(reports)  # type: ignore[arg-type]
            if revised:
                for i, r in enumerate(reports):
                    if r.role == analyst.role:
                        reports[i] = revised
                        revisions_made.append(
                            f"{analyst.role}: revised after challenges"
                        )

        return DebateResult(
            round_number=round_number,
            challenges_raised=challenges_raised,
            revisions_made=revisions_made,
        )

    def _synthesize(
        self,
        reports: list[AnalystReport],
        debate_history: list[DebateResult],
        *,
        case: dict[str, Any] | None = None,
        theme_ctx: dict[str, Any] | None = None,
        symbol: str = "",
        data_quality: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """分轨合议；未知角色回退到信号极性（兼容测试 mock）。"""
        case = dict(case or {})
        known = {"market", "fundamentals", "news", "macro", "risk"}
        has_known = any(r.role in known for r in reports)

        if has_known:
            weights = dict(case.get("role_weights") or {})
            tracks = build_tracks(reports, role_weights=weights)
            return manager_synthesis(
                tracks,
                case=case,
                theme_ctx=theme_ctx,
                symbol=symbol,
                debate_rounds=len(debate_history),
                data_quality=data_quality,
            )

        # Fallback for mock / custom roles in unit tests
        avg_confidence = sum(r.confidence for r in reports) / max(len(reports), 1)
        bull, bear = self._count_signals(reports)
        recommendation = self._recommendation(bull, bear)
        return {
            "recommendation": recommendation,
            "confidence": round(avg_confidence, 3),
            "bull_signals": bull,
            "bear_signals": bear,
            "risk_count": sum(len(r.risks) for r in reports),
            "debate_rounds_completed": len(debate_history),
            "analyst_count": len(reports),
            "tracks": {},
            "conflicts": [],
            "hypothesis": {},
        }

    @staticmethod
    def _count_signals(reports: list[AnalystReport]) -> tuple[int, int]:
        bull_words = ("buy", "bull", "positive", "up", "long")
        bear_words = ("sell", "bear", "negative", "down", "short")
        bull = sum(
            1
            for r in reports
            for s in r.signals
            if any(w in s.lower() for w in bull_words)
        )
        bear = sum(
            1
            for r in reports
            for s in r.signals
            if any(w in s.lower() for w in bear_words)
        )
        return bull, bear

    @staticmethod
    def _recommendation(bull_count: int, bear_count: int) -> str:
        if bull_count > bear_count:
            return "positive"
        if bear_count > bull_count:
            return "negative"
        return "neutral"
