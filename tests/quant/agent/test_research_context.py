"""研究上下文装配与空证据阻断契约。"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from quant.agent.bridge import ResearchToBacktestBridge
from quant.agent.engine import ResearchEngine
from quant.data.research.base import ProviderResult
from quant.services.research_context import (
    ResearchProviders,
    build_research_context,
)

AS_OF = date(2026, 1, 31)


def _bars(count: int = 40, *, latest: date = date(2026, 1, 30)):
    start = latest - timedelta(days=count - 1)
    return [
        {
            "date": (start + timedelta(days=index)).isoformat(),
            "open": 100.0 + index,
            "high": 101.0 + index,
            "low": 99.0 + index,
            "close": 100.0 + index,
            "volume": 1_000_000 + index,
        }
        for index in range(count)
    ]


def _result(data, observed_at: str = "2026-01-30", status: str = "ok"):
    return ProviderResult(status=status, data=data, observed_at=observed_at)


def _providers(**overrides):
    values = {
        "bars": lambda _symbol, _start, _end: _result(_bars()),
        "news": lambda _symbol: _result([
            {"title": "profit growth", "published_at": "2026-01-30"},
        ]),
        "fundamentals": lambda _symbol: _result(
            {"pe_ratio": 12.0, "roe": 18.0}, "2025-12-31",
        ),
        "macro": lambda: _result(
            {"cpi_yoy": 1.0, "pmi": 51.0, "lpr_1y": 3.0}, "2026-01",
        ),
        "factors": lambda _bars, _symbol: _result({"mom_20": 0.2}),
    }
    values.update(overrides)
    return ResearchProviders(**values)


def test_assembly_passes_news_fundamentals_macro_and_factors():
    context = build_research_context(
        "600519", providers=_providers(), as_of=AS_OF,
    )

    assert context.news[0]["title"] == "profit growth"
    assert context.fundamentals["roe"] == 18.0
    assert context.macro["pmi"] == 51.0
    assert context.factor_values["mom_20"] == pytest.approx(0.2)
    assert set(context.data_quality) == {
        "bars", "news", "fundamentals", "macro", "factors",
    }
    assert all(
        quality["status"] == "ok"
        for quality in context.data_quality.values()
    )


def test_stale_payload_is_quarantined_from_analysts():
    context = build_research_context(
        "600519",
        providers=_providers(
            bars=lambda _symbol, _start, _end: _result(
                _bars(latest=date(2025, 1, 1)),
                observed_at="2025-01-01",
                status="stale",
            ),
        ),
        as_of=AS_OF,
    )

    assert context.data_quality["bars"]["status"] == "stale"
    assert context.data_quality["factors"]["status"] == "stale"
    assert context.bars == []
    assert context.factor_values == {}


def test_default_factor_provider_uses_real_price_panel():
    providers = ResearchProviders(
        bars=lambda _symbol, _start, _end: _result(_bars()),
        news=lambda _symbol: ProviderResult(status="empty", data=[]),
        fundamentals=lambda _symbol: ProviderResult(status="empty"),
        macro=lambda: ProviderResult(status="empty"),
    )

    context = build_research_context("600519", providers=providers, as_of=AS_OF)

    closes = [bar["close"] for bar in _bars()]
    assert context.factor_values["mom_20"] == pytest.approx(
        closes[-1] / closes[-21] - 1.0,
    )
    assert context.data_quality["factors"]["status"] == "ok"


def test_empty_evidence_is_not_ready_and_has_no_default_config():
    context = build_research_context(
        "600519",
        providers=_providers(
            bars=lambda _symbol, _start, _end: ProviderResult(status="empty", data=[]),
            news=lambda _symbol: ProviderResult(status="empty", data=[]),
            fundamentals=lambda _symbol: ProviderResult(status="empty"),
            macro=lambda: ProviderResult(status="empty"),
        ),
        as_of=AS_OF,
    )

    report = ResearchEngine(analysts=[], debate_rounds=0).research(context)
    config = ResearchToBacktestBridge().generate_config(report)

    assert report.status == "insufficient_evidence"
    assert report.recommendation == "not_ready"
    assert report.confidence == 0.0
    assert config.strategy_type == ""
    assert config.strategy_params == {}
    assert config.factor_weights == {}
    assert config.risk_constraints == {}
