"""Contracts for the multi-agent research engine foundation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from quant.agent.engine import DebateResult, ResearchEngine, ResearchReport
from quant.agent.roles.base import AnalystReport, BaseAnalyst, ResearchContext
from quant.agent.tracks import TrackConclusion, manager_synthesis


class MockAnalyst(BaseAnalyst):
    role = "mock"
    description = "Mock analyst for testing"

    def system_prompt(self) -> str:
        return "You are a mock analyst."

    def analyze(self, context: ResearchContext) -> AnalystReport:
        if context.symbol == "FAIL":
            raise ValueError("intentional failure")
        return AnalystReport(
            role=self.role,
            summary=f"Analysis of {context.symbol}",
            confidence=0.8,
            signals=["positive"],
            risks=["mock_risk"],
        )


class BullishAnalyst(BaseAnalyst):
    role = "bull"

    def system_prompt(self) -> str:
        return "Bullish"

    def analyze(self, _context: ResearchContext) -> AnalystReport:
        return AnalystReport(
            role=self.role, summary="Bullish", confidence=0.9,
            signals=["buy", "long"],
        )


class BearishAnalyst(BaseAnalyst):
    role = "bear"

    def system_prompt(self) -> str:
        return "Bearish"

    def analyze(self, _context: ResearchContext) -> AnalystReport:
        return AnalystReport(
            role=self.role, summary="Bearish", confidence=0.7,
            signals=["sell", "short"],
        )


def _context(symbol: str = "600519") -> ResearchContext:
    return ResearchContext(
        symbol=symbol,
        bars=[{"date": "2026-01-30", "close": 100.0}],
    )


class TestResearchContext:
    def test_context_is_frozen(self):
        ctx = ResearchContext(symbol="600519")
        with pytest.raises(AttributeError):
            ctx.symbol = "000001"

    def test_context_has_defaults(self):
        ctx = ResearchContext(symbol="600519")
        assert ctx.market == "A"
        assert ctx.depth == "standard"
        assert ctx.bars == []
        assert ctx.news == []
        assert ctx.fundamentals == {}


class TestAnalystReport:
    def test_report_structure(self):
        report = AnalystReport(role="test", summary="ok", confidence=0.5)
        assert report.signals == []
        assert report.risks == []
        assert report.data == {}
        assert report.challenges == []


class TestResearchEngine:
    def test_single_analyst(self):
        engine = ResearchEngine(analysts=[MockAnalyst()], debate_rounds=0)
        result = engine.research(_context())
        assert isinstance(result, ResearchReport)
        assert result.symbol == "600519"
        assert len(result.analyst_reports) == 1
        assert result.analyst_reports[0].role == "mock"

    def test_multiple_analysts(self):
        engine = ResearchEngine(
            analysts=[BullishAnalyst(), BearishAnalyst()],
            debate_rounds=1,
        )
        result = engine.research(_context())
        assert len(result.analyst_reports) == 2
        assert result.confidence == pytest.approx(0.8)

    def test_analyst_failure_graceful(self):
        engine = ResearchEngine(analysts=[MockAnalyst()], debate_rounds=0)
        result = engine.research(_context("FAIL"))
        assert len(result.analyst_reports) == 1
        assert result.analyst_reports[0].confidence == 0.0
        assert "analyst_error" in result.analyst_reports[0].risks

    def test_synthesis_positive(self):
        engine = ResearchEngine(
            analysts=[BullishAnalyst(), BullishAnalyst()],
            debate_rounds=0,
        )
        result = engine.research(_context())
        assert result.recommendation == "positive"

    def test_synthesis_negative(self):
        engine = ResearchEngine(
            analysts=[BearishAnalyst(), BearishAnalyst()],
            debate_rounds=0,
        )
        result = engine.research(_context())
        assert result.recommendation == "negative"

    def test_synthesis_neutral(self):
        engine = ResearchEngine(
            analysts=[BullishAnalyst(), BearishAnalyst()],
            debate_rounds=0,
        )
        result = engine.research(_context())
        assert result.recommendation == "neutral"

    def test_debate_rounds_recorded(self):
        engine = ResearchEngine(
            analysts=[BullishAnalyst(), BearishAnalyst()],
            debate_rounds=2,
        )
        result = engine.research(_context())
        assert len(result.debate_history) == 2
        for debate in result.debate_history:
            assert isinstance(debate, DebateResult)

    def test_zero_debate_rounds(self):
        engine = ResearchEngine(analysts=[MockAnalyst()], debate_rounds=0)
        result = engine.research(_context())
        assert len(result.debate_history) == 0

    def test_empty_evidence_skips_analyst_execution(self):
        engine = ResearchEngine(analysts=[MockAnalyst()], debate_rounds=2)

        result = engine.research(ResearchContext(symbol="600519"))

        assert result.status == "insufficient_evidence"
        assert result.recommendation == "not_ready"
        assert result.analyst_reports == []
        assert result.debate_history == []


class TestBaseAnalyst:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            BaseAnalyst()

    def test_subclass_must_implement(self):
        class Incomplete(BaseAnalyst):
            pass
        with pytest.raises(TypeError):
            Incomplete()

    def test_default_challenge_returns_empty(self):
        analyst = MockAnalyst()
        report = AnalystReport(role="other", summary="x", confidence=0.5)
        assert analyst.challenge(report) == []

    def test_default_revise_returns_none(self):
        analyst = MockAnalyst()
        assert analyst.revise([]) is None


def _playbook_stub() -> SimpleNamespace:
    return SimpleNamespace(
        max_position_pct=0.05,
        holding_horizon_days=3,
        kill_criteria="退潮",
        tradeable=False,
        action="watch",
        size_mult=0.0,
        eligibility={"ok": False},
        execution={},
        research_scale={},
        one_day_tour=False,
        universe=["600519"],
        to_dict=lambda: {"action": "watch"},
    )


class TestManagerSynthesis:
    def test_data_quality_scales_confidence_and_stance(self):
        tracks = {
            "price": TrackConclusion(
                track="price",
                stance="positive",
                confidence=0.8,
                weight=1.0,
                roles=["market"],
            ),
        }

        synthesis = manager_synthesis(
            tracks,
            case={"case_type": "trend", "holding_horizon_days": 5},
            data_quality={"bars": {"status": "stale"}},
        )

        scale = synthesis["dq_scale_mult"]
        assert scale < 0.85
        assert synthesis["recommendation"] == "neutral"
        assert synthesis["confidence"] == round(0.8 * scale, 3)
        assert synthesis["dq_gaps"] == ["bars:stale"]
        assert synthesis["hypothesis"]["dq_gaps"] == ["bars:stale"]

    def test_envelope_narrative_and_counters_are_preserved(self, monkeypatch):
        captured = {}

        def fake_build(symbol, **kwargs):
            captured["symbol"] = symbol
            captured.update(kwargs)
            captured["position_envelope"] = dict(kwargs["position_envelope"])
            return _playbook_stub()

        monkeypatch.setattr(
            "quant.agent.strategy_playbook.build_strategy_playbook", fake_build,
        )
        tracks = {
            "price": TrackConclusion(
                track="price",
                stance="positive",
                confidence=0.8,
                weight=0.6,
                roles=["market", "risk"],
                risks=["risk_a"],
            ),
            "event": TrackConclusion(
                track="event",
                stance="negative",
                confidence=0.7,
                weight=0.4,
                roles=["news"],
            ),
        }

        synthesis = manager_synthesis(
            tracks,
            symbol="600519",
            case={
                "case_type": "risk_off",
                "structure_role": "follower",
                "holding_horizon_days": 3,
                "kill_criteria": "退潮",
            },
            debate_rounds=2,
        )

        assert captured["symbol"] == "600519"
        assert captured["position_envelope"] == {
            "max_position_pct": 0.05,
            "holding_horizon_days": 3,
            "kill_criteria": "退潮",
        }
        assert synthesis["position_envelope"]["action"] == "watch"
        assert synthesis["bull_case"] == "price偏多"
        assert synthesis["bear_case"] == "event偏空"
        assert "身份=risk_off/follower" in synthesis["base_case"]
        assert "冲突=1组" in synthesis["base_case"]
        assert synthesis["debate_rounds_completed"] == 2
        assert synthesis["analyst_count"] == 3
        assert synthesis["risk_count"] == 1
