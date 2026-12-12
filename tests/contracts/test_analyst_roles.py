"""Contracts for the 5 concrete analyst roles."""

from __future__ import annotations

import pytest

from quant.agent.roles import (
    BaseAnalyst,
    FundamentalsAnalyst,
    MacroAnalyst,
    MarketAnalyst,
    NewsAnalyst,
    ResearchContext,
    RiskAnalyst,
)


def _make_bars(n: int = 30, base: float = 100.0) -> list[dict]:
    return [{"close": base + i * 0.5, "high": base + i, "low": base - 1}
            for i in range(n)]


class TestMarketAnalyst:
    def test_empty_bars(self):
        analyst = MarketAnalyst()
        report = analyst.analyze(ResearchContext(symbol="600519"))
        assert report.confidence == 0.0
        assert "missing_bars" in report.risks

    def test_uptrend_detection(self):
        analyst = MarketAnalyst()
        bars = [{"close": 100 + i * 2} for i in range(30)]
        report = analyst.analyze(ResearchContext(symbol="600519", bars=bars))
        assert "short_term_uptrend" in report.signals
        assert report.confidence > 0

    def test_downtrend_detection(self):
        analyst = MarketAnalyst()
        bars = [{"close": 200 - i * 2} for i in range(30)]
        report = analyst.analyze(ResearchContext(symbol="600519", bars=bars))
        assert "short_term_downtrend" in report.signals

    def test_factor_signals(self):
        analyst = MarketAnalyst()
        report = analyst.analyze(ResearchContext(
            symbol="600519", bars=_make_bars(),
            factor_values={"momentum": 0.5},
        ))
        assert any("momentum_positive" in s for s in report.signals)

    def test_system_prompt(self):
        assert "技术面" in MarketAnalyst().system_prompt()

    def test_verdict_layout_and_near_window(self):
        analyst = MarketAnalyst()
        bars = [{"close": 200 - i * 2} for i in range(30)]
        report = analyst.analyze(ResearchContext(
            symbol="000811",
            bars=bars,
            case={"theme_label": "通用设备", "structure_role": "core",
                  "lifecycle": "ferment", "case_type": "theme_beta"},
        ))
        assert "【判断】" in report.summary
        assert "【依据】" in report.summary
        assert "【角度】" in report.summary
        assert "【失效】" in report.summary
        assert report.data.get("verdict")
        assert "近20日" in report.summary
        assert "中军" in report.summary


class TestFundamentalsAnalyst:
    def test_empty_fundamentals(self):
        analyst = FundamentalsAnalyst()
        report = analyst.analyze(ResearchContext(symbol="600519"))
        assert report.confidence == 0.0
        assert "missing_fundamentals" in report.risks

    def test_undervalued(self):
        analyst = FundamentalsAnalyst()
        report = analyst.analyze(ResearchContext(
            symbol="600519",
            fundamentals={"pe_ratio": 8, "pb_ratio": 1.5, "roe": 20,
                          "revenue_growth": 25, "debt_to_equity": 30},
        ))
        assert "undervalued_low_pe" in report.signals
        assert "strong_profitability" in report.signals
        assert "high_growth" in report.signals
        assert report.confidence > 0.5

    def test_overvalued(self):
        analyst = FundamentalsAnalyst()
        report = analyst.analyze(ResearchContext(
            symbol="600519",
            fundamentals={"pe_ratio": 80, "pb_ratio": 15, "roe": 3,
                          "revenue_growth": -5, "debt_to_equity": 80},
        ))
        assert "overvalued_high_pe" in report.signals
        assert "valuation_risk" in report.risks
        assert "high_leverage" in report.risks

    @pytest.mark.parametrize(
        ("fundamentals", "expected_signal", "missing_field"),
        [
            (
                {"pe_ratio": 0, "pb_ratio": 1.2, "roe": 20,
                 "revenue_growth": 10, "debt_to_equity": 30},
                "low_pb_with_quality",
                "pe",
            ),
            (
                {"pe_ratio": 8, "pb_ratio": 0, "roe": 20,
                 "revenue_growth": 10, "debt_to_equity": 30},
                "undervalued_low_pe",
                "pb",
            ),
        ],
    )
    def test_partial_valuation_data_remains_usable(
        self, fundamentals, expected_signal, missing_field,
    ):
        report = FundamentalsAnalyst().analyze(ResearchContext(
            symbol="600519", fundamentals=fundamentals,
        ))
        assert expected_signal in report.signals
        assert "valuation_unavailable" in report.risks
        assert "skip_absolute_valuation" not in report.risks
        assert report.data[missing_field] is None
        assert report.data["valuation_missing"] is False

    def test_missing_valuation_data_skips_absolute_valuation(self):
        report = FundamentalsAnalyst().analyze(ResearchContext(
            symbol="600519",
            fundamentals={"pe_ratio": 0, "pb_ratio": 0, "roe": 20,
                          "revenue_growth": 10, "debt_to_equity": 30},
        ))
        assert "skip_absolute_valuation" in report.risks
        assert report.data["field_anomaly"] is True
        assert report.data["pe"] is None
        assert report.data["pb"] is None
        assert report.data["verdict"].startswith("估值字段不可用")

    def test_system_prompt(self):
        assert "基本面" in FundamentalsAnalyst().system_prompt()

    def test_verdict_layout(self):
        analyst = FundamentalsAnalyst()
        report = analyst.analyze(ResearchContext(
            symbol="600519",
            fundamentals={"pe_ratio": 8, "pb_ratio": 1.5, "roe": 20,
                          "revenue_growth": 25, "debt_to_equity": 30},
            case={"structure_role": "core", "case_type": "theme_beta"},
        ))
        assert "【判断】" in report.summary
        assert "PEG" in report.summary
        assert report.data.get("peg") is not None


class TestNewsAnalyst:
    def test_empty_news(self):
        analyst = NewsAnalyst()
        report = analyst.analyze(ResearchContext(symbol="600519"))
        assert "missing_news" in report.risks

    def test_positive_sentiment(self):
        analyst = NewsAnalyst()
        news = [
            {"title": "Stock surges on profit growth"},
            {"title": "Company reports strong earnings"},
            {"title": "Stock rally continues"},
        ]
        report = analyst.analyze(ResearchContext(symbol="600519", news=news))
        assert "positive_news_sentiment" in report.signals

    def test_negative_sentiment(self):
        analyst = NewsAnalyst()
        news = [
            {"title": "Stock falls on earnings miss"},
            {"title": "Company faces regulatory risk"},
        ]
        report = analyst.analyze(ResearchContext(symbol="600519", news=news))
        assert "negative_news_sentiment" in report.signals
        assert len(report.risks) > 0

    def test_system_prompt(self):
        assert "新闻" in NewsAnalyst().system_prompt()

    def test_verdict_layout(self):
        analyst = NewsAnalyst()
        news = [
            {"title": "公司发布业绩预增公告"},
            {"title": "Stock surges on profit growth"},
        ]
        report = analyst.analyze(ResearchContext(symbol="600519", news=news))
        assert "【判断】" in report.summary
        assert "窗口" in report.summary


class TestMacroAnalyst:
    def test_empty_macro(self):
        analyst = MacroAnalyst()
        report = analyst.analyze(ResearchContext(symbol="600519"))
        assert "missing_macro" in report.risks

    def test_favorable_environment(self):
        analyst = MacroAnalyst()
        report = analyst.analyze(ResearchContext(
            symbol="600519",
            macro={"cpi_yoy": 2.0, "pmi": 52, "lpr_1y": 3.2, "usd_cny": 7.0},
        ))
        assert "manufacturing_expansion" in report.signals
        assert "accommodative_monetary_policy" in report.signals
        assert len(report.risks) == 0

    def test_unfavorable_environment(self):
        analyst = MacroAnalyst()
        report = analyst.analyze(ResearchContext(
            symbol="600519",
            macro={"cpi_yoy": 4.5, "pmi": 47, "lpr_1y": 4.5, "usd_cny": 7.5},
        ))
        assert "manufacturing_contraction" in report.signals
        assert "economic_slowdown" in report.risks
        assert "inflation_pressure" in report.risks
        assert "currency_depreciation" in report.risks

    def test_system_prompt(self):
        assert "宏观" in MacroAnalyst().system_prompt()

    def test_verdict_layout(self):
        analyst = MacroAnalyst()
        report = analyst.analyze(ResearchContext(
            symbol="000811",
            macro={"cpi_yoy": 2.0, "pmi": 52, "lpr_1y": 3.2, "usd_cny": 7.0},
            case={"theme_label": "通用设备", "structure_role": "core"},
        ))
        assert "【判断】" in report.summary
        assert "高β" in report.summary or "β" in report.summary

    def test_threshold_boundaries(self):
        report = MacroAnalyst().analyze(ResearchContext(
            symbol="600519",
            macro={"cpi_yoy": 3.0, "pmi": 50, "lpr_1y": 3.5, "usd_cny": 7.3},
        ))

        assert "manufacturing_expansion" in report.signals
        assert "accommodative_monetary_policy" not in report.signals
        assert report.risks == []

    def test_high_beta_headwind_and_liquidity_signals(self):
        report = MacroAnalyst().analyze(ResearchContext(
            symbol="000811",
            macro={"cpi_yoy": 1.0, "pmi": 49, "lpr_1y": 3.0, "usd_cny": 7.0},
            case={"theme_label": "通用设备", "structure_role": "core"},
        ))

        assert "manufacturing_contraction" in report.signals
        assert "macro_negative_for_high_beta" in report.signals
        assert "accommodative_monetary_policy" in report.signals
        assert "liquidity_supports_high_beta" in report.signals
        assert "economic_slowdown" in report.risks
        assert "high_beta_macro_headwind" in report.risks
        assert report.confidence == pytest.approx(0.56)
        assert report.data["industry_beta"] == "high_beta"

    def test_invalid_numbers_are_ignored(self):
        report = MacroAnalyst().analyze(ResearchContext(
            symbol="600519",
            macro={
                "cpi_yoy": "bad", "pmi": "bad", "lpr_1y": "bad", "usd_cny": "bad",
            },
        ))

        assert report.signals == []
        assert report.risks == []
        assert report.confidence == pytest.approx(0.8)
        assert report.data["cpi"] is None
        assert report.data["pmi"] is None
        assert report.data["lpr"] is None
        assert report.data["fx"] is None


class TestRiskAnalyst:
    def test_empty_bars(self):
        analyst = RiskAnalyst()
        report = analyst.analyze(ResearchContext(symbol="600519"))
        assert "missing_data" in report.risks

    def test_low_volatility(self):
        analyst = RiskAnalyst()
        bars = [{"close": 100 + (i % 3) * 0.1} for i in range(30)]
        report = analyst.analyze(ResearchContext(symbol="600519", bars=bars))
        assert "low_volatility" in report.signals
        assert report.data["suggested_stop_loss_pct"] == 0.05

    def test_high_volatility(self):
        analyst = RiskAnalyst()
        bars = [{"close": 100 * (1 + (i % 5) * 0.05)} for i in range(30)]
        report = analyst.analyze(ResearchContext(symbol="600519", bars=bars))
        assert len(report.risks) > 0
        assert report.data["annual_volatility"] > 0

    def test_position_sizing(self):
        analyst = RiskAnalyst()
        report = analyst.analyze(
            ResearchContext(symbol="600519", bars=_make_bars())
        )
        pos = report.data["suggested_max_position_pct"]
        assert 0.05 <= pos <= 0.20

    def test_single_bar_has_insufficient_risk_history(self):
        report = RiskAnalyst().analyze(ResearchContext(
            symbol="600519", bars=[{"close": 100}],
        ))
        assert report.confidence == 0.0
        assert "insufficient_history" in report.risks

    def test_risk_off_follower_uses_tightest_envelope(self):
        report = RiskAnalyst().analyze(ResearchContext(
            symbol="600519",
            bars=_make_bars(),
            case={"case_type": "risk_off", "structure_role": "follower"},
        ))
        assert report.data["suggested_max_position_pct"] == 0.05
        assert report.data["suggested_stop_loss_pct"] == 0.03
        assert "risk_off_envelope" in report.signals
        assert "follower_liquidity_risk" in report.risks

    def test_system_prompt(self):
        assert "风险" in RiskAnalyst().system_prompt()

    def test_verdict_layout(self):
        analyst = RiskAnalyst()
        report = analyst.analyze(ResearchContext(
            symbol="600519",
            bars=_make_bars(),
            case={"case_type": "theme_beta", "structure_role": "core",
                  "holding_horizon_days": 3, "kill_criteria": "主题退潮"},
        ))
        assert "【判断】" in report.summary
        assert "仓位" in report.summary
        assert "主题退潮" in report.summary


class TestAllRolesInheritance:
    def test_all_inherit_base(self):
        for cls in (MarketAnalyst, FundamentalsAnalyst, NewsAnalyst,
                    MacroAnalyst, RiskAnalyst):
            assert issubclass(cls, BaseAnalyst)

    def test_all_have_role(self):
        for cls in (MarketAnalyst, FundamentalsAnalyst, NewsAnalyst,
                    MacroAnalyst, RiskAnalyst):
            assert len(cls.role) > 0

    def test_all_have_prompt(self):
        for cls in (MarketAnalyst, FundamentalsAnalyst, NewsAnalyst,
                    MacroAnalyst, RiskAnalyst):
            assert len(cls().system_prompt()) > 20
