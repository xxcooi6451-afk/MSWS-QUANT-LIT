"""Contracts for LLM-enhanced analyst analysis."""

from __future__ import annotations

from quant.agent.engine import ResearchEngine
from quant.agent.roles import MarketAnalyst, ResearchContext
from quant.agent.roles.base import AnalystReport


class MockLLMRouter:
    """Mock router that returns a canned response."""

    def __init__(self, response: str = "LLM interpretation of the data."):
        self.response = response
        self.call_log: list[tuple[str, list]] = []

    def call(self, role: str, messages: list) -> str:
        self.call_log.append((role, messages))
        return self.response


class FailingLLMRouter:
    """Mock router that always fails."""

    def call(self, _role: str, _messages: list) -> str:
        raise ConnectionError("LLM is down")


def _make_bars(n: int = 30) -> list[dict]:
    return [{"close": 100 + i * 2} for i in range(n)]


class TestAnalyzeWithLLM:
    def test_no_llm_router_returns_rule_based(self):
        analyst = MarketAnalyst()  # No LLM router
        context = ResearchContext(symbol="600519", bars=_make_bars())
        report = analyst.analyze_with_llm(context)
        assert "LLM" not in report.summary
        assert report.data.get("llm_enhanced") is not True

    def test_with_llm_router_adds_enhancement(self):
        mock = MockLLMRouter(response="Trend is strong but overextended.")
        analyst = MarketAnalyst(llm_router=mock)
        context = ResearchContext(symbol="600519", bars=_make_bars())
        report = analyst.analyze_with_llm(context)

        # Original signals preserved
        assert "short_term_uptrend" in report.signals
        # LLM enhancement added to summary
        assert "overextended" in report.summary
        assert report.data.get("llm_enhanced") is True

    def test_llm_failure_graceful_fallback(self):
        analyst = MarketAnalyst(llm_router=FailingLLMRouter())
        context = ResearchContext(symbol="600519", bars=_make_bars())
        report = analyst.analyze_with_llm(context)

        # Falls back to rule-based result without crashing
        assert "short_term_uptrend" in report.signals
        assert report.data.get("llm_enhanced") is not True

    def test_llm_receives_domain_specific_prompt(self):
        mock = MockLLMRouter()
        analyst = MarketAnalyst(llm_router=mock)
        context = ResearchContext(symbol="600519", bars=_make_bars())
        analyst.analyze_with_llm(context)

        # Verify LLM was called with the correct role
        assert len(mock.call_log) == 1
        role, messages = mock.call_log[0]
        assert role == "market"

        # Verify the prompt includes domain-specific content
        user_msg = messages[1]["content"]
        for term in ("价格形态", "量价", "支撑/阻力", "反转风险"):
            assert term in user_msg

    def test_short_llm_response_not_added(self):
        """LLM responses under 10 chars are ignored."""
        mock = MockLLMRouter(response="ok")
        analyst = MarketAnalyst(llm_router=mock)
        context = ResearchContext(symbol="600519", bars=_make_bars())
        report = analyst.analyze_with_llm(context)
        assert "ok" not in report.summary
        assert report.data.get("llm_enhanced") is not True


class TestResearchEngineWithLLM:
    def test_engine_uses_llm_when_router_provided(self):
        mock = MockLLMRouter(response="Enhanced interpretation.")
        analyst = MarketAnalyst(llm_router=mock)
        engine = ResearchEngine(analysts=[analyst], debate_rounds=0,
                                 llm_router=mock)
        context = ResearchContext(symbol="600519", bars=_make_bars())
        result = engine.research(context)

        assert len(result.analyst_reports) == 1
        assert "Enhanced interpretation" in result.analyst_reports[0].summary
        assert result.analyst_reports[0].data.get("llm_enhanced") is True

    def test_engine_without_llm_router_uses_rules(self):
        analyst = MarketAnalyst()
        engine = ResearchEngine(analysts=[analyst], debate_rounds=0)
        context = ResearchContext(symbol="600519", bars=_make_bars())
        result = engine.research(context)

        assert len(result.analyst_reports) == 1
        assert "llm_enhanced" not in result.analyst_reports[0].data


class TestDomainSpecificPrompts:
    """Verify each analyst has a domain-specific LLM prompt."""

    def test_market_prompt_mentions_chart(self):
        from quant.agent.roles.market_analyst import MarketAnalyst
        analyst = MarketAnalyst()
        report = AnalystReport(role="market", summary="test", confidence=0.5)
        context = ResearchContext(symbol="X", bars=_make_bars())
        prompt = analyst._build_llm_prompt(report, context)
        for term in ("价格形态", "量价", "支撑/阻力", "反转风险"):
            assert term in prompt

    def test_fundamentals_prompt_mentions_peg(self):
        from quant.agent.roles.fundamentals import FundamentalsAnalyst
        analyst = FundamentalsAnalyst()
        report = AnalystReport(role="fundamentals", summary="test", confidence=0.5)
        context = ResearchContext(
            symbol="X",
            fundamentals={"pe_ratio": 10, "pb_ratio": 2, "roe": 15,
                          "revenue_growth": 20, "debt_to_equity": 30},
        )
        prompt = analyst._build_llm_prompt(report, context)
        assert "PEG" in prompt
        assert "同行业" in prompt
        assert "一次性损益" in prompt

    def test_news_prompt_mentions_nuance(self):
        from quant.agent.roles.news import NewsAnalyst
        analyst = NewsAnalyst()
        report = AnalystReport(role="news", summary="test", confidence=0.5)
        context = ResearchContext(
            symbol="X",
            news=[{"title": "Stock rises"}],
        )
        prompt = analyst._build_llm_prompt(report, context)
        for term in ("隐含负面含义", "讽刺", "淡化", "误导性表述"):
            assert term in prompt

    def test_risk_prompt_mentions_tail(self):
        from quant.agent.roles.risk import RiskAnalyst
        analyst = RiskAnalyst()
        report = AnalystReport(role="risk", summary="test", confidence=0.5,
                               data={"annual_volatility": 0.3})
        context = ResearchContext(symbol="X", bars=_make_bars())
        prompt = analyst._build_llm_prompt(report, context)
        for term in ("尾部风险", "集中持仓", "对冲"):
            assert term in prompt
