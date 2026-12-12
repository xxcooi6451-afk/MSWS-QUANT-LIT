"""Contract: /api/research endpoint must wire the full research pipeline."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROUTES = ROOT / "deploy" / "http_get_routes.py"
RESEARCH_SERVICE = ROOT / "quant" / "services" / "multi_role_research.py"
RESEARCH_BRIDGE = ROOT / "quant" / "agent" / "bridge.py"


def test_research_route_is_registered():
    text = ROUTES.read_text(encoding="utf-8")
    assert "/api/research" in text


def test_research_route_is_in_api_registry():
    metadata = (ROOT / "deploy" / "http_metadata.py").read_text(encoding="utf-8")
    assert "'path': '/api/research'" in metadata
    assert "'auth': True" in metadata


def test_research_route_requires_symbol():
    text = ROUTES.read_text(encoding="utf-8")
    assert "symbol" in text
    assert "re.fullmatch(r'[A-Za-z0-9._-]{1,20}', symbol)" in text


def test_research_uses_all_five_analysts():
    text = RESEARCH_SERVICE.read_text(encoding="utf-8")
    for role in ("MarketAnalyst", "FundamentalsAnalyst", "NewsAnalyst",
                 "MacroAnalyst", "RiskAnalyst"):
        assert role in text


def test_research_uses_bridge():
    text = RESEARCH_SERVICE.read_text(encoding="utf-8")
    assert "ResearchToBacktestBridge" in text
    assert "generate_config" in text


def test_research_returns_backtest_config():
    service_text = RESEARCH_SERVICE.read_text(encoding="utf-8")
    bridge_text = RESEARCH_BRIDGE.read_text(encoding="utf-8")
    assert "backtest_config" in service_text
    assert "strategy_type" in bridge_text
    assert "risk_constraints" in bridge_text


def test_research_has_error_handling():
    text = ROUTES.read_text(encoding="utf-8")
    assert "internal_error" in text


def test_research_frontend_uses_safe_html_sink():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "research.js").read_text(
        encoding="utf-8"
    )
    assert ".innerHTML" not in frontend
    assert "VibeUtils.setHTML" in frontend


def test_research_price_bar_fetch_isolated_and_safe():
    from deploy.http_get_routes import GetRouteMixin

    calls = []

    def fetch_klines(symbol, start, end):
        calls.append((symbol, start, end))
        return [{"date": "2024-01-02", "close": 100.0}]

    bars = GetRouteMixin._fetch_research_bars(
        "600519", fetch_klines, today=date(2026, 10, 23)
    )
    assert bars == [{"date": "2024-01-02", "close": 100.0}]
    assert calls == [("600519", "2025-10-23", "2026-10-23")]

    def failing_fetch(*_args):
        raise RuntimeError("upstream unavailable")

    assert GetRouteMixin._fetch_research_bars("600519", failing_fetch) == []


def test_research_price_bar_strict_mode_preserves_failure(monkeypatch):
    from deploy import core

    def failing_open(*_args, **_kwargs):
        raise ConnectionError("upstream unavailable")

    monkeypatch.setattr(core, "urlopen", failing_open)

    with pytest.raises(ConnectionError):
        core.tencent_klines(
            "600519", "2026-01-01", "2026-01-31", strict=True,
        )
    assert core.tencent_klines("600519", "2026-01-01", "2026-01-31") == []


def test_research_router_reuses_chat_settings_and_sensitive_key(monkeypatch):
    """Research must use the same UI settings and in-memory key as chat."""
    from deploy.http_get_routes import GetRouteMixin

    for name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    class FakeApp:
        def get_settings(self):
            return {
                "base_url": "https://chat.example.test/v1",
                "model": "chat-model",
                "temperature": 0.2,
            }

        def _get_sensitive_setting(self, name, env_var):
            assert (name, env_var) == ("api_key", "OPENAI_API_KEY")
            return "chat-secret"

    calls = []

    def fake_chat_completion(**kwargs):
        calls.append(kwargs)
        return "ok"

    monkeypatch.setattr(
        "quant.services.llm_client.chat_completion", fake_chat_completion
    )

    router = GetRouteMixin._build_research_router(FakeApp())
    result = router.call("market", [{"role": "user", "content": "test"}])

    assert result == "ok"
    assert calls == [{
        "base_url": "https://chat.example.test/v1",
        "api_key": "chat-secret",
        "model": "chat-model",
        "messages": [{"role": "user", "content": "test"}],
        "temperature": 0.2,
        "timeout": 20,
    }]


def test_research_llm_enhancement_requires_explicit_opt_in():
    """LLM calls must be opt-in because research runs in a GET request."""
    from deploy.http_get_routes import GetRouteMixin

    assert GetRouteMixin._research_llm_enabled({}) is False
    assert GetRouteMixin._research_llm_enabled({"llm": ["0"]}) is False
    assert GetRouteMixin._research_llm_enabled({"llm": ["false"]}) is False
    assert GetRouteMixin._research_llm_enabled({"llm": ["1"]}) is True
    assert GetRouteMixin._research_llm_enabled({"llm": ["true"]}) is True
    with pytest.raises(ValueError):
        GetRouteMixin._research_llm_enabled({"llm": ["maybe"]})


def test_research_frontend_provides_explicit_llm_opt_in():
    frontend = (ROOT / "deploy" / "frontend" / "js" / "research.js").read_text(
        encoding="utf-8"
    )
    assert "research-llm" in frontend
    assert "'&llm=' + llmEnabled" in frontend


def _run_research_route(monkeypatch, providers, as_of=date(2026, 1, 31)):
    from deploy.http_get_routes import GetRouteMixin
    from quant.services import multi_role_research as research_service

    original_build = research_service.build_research_context
    captured = {}

    def build_with_test_sources(
        _symbol, *, providers, as_of=None, theme_ctx=None,
    ):
        captured["route_providers"] = providers
        captured["route_as_of"] = as_of
        captured["theme_ctx"] = theme_ctx
        context = original_build(
            _symbol,
            providers=test_providers,
            as_of=test_as_of,
            theme_ctx=theme_ctx,
        )
        captured["context"] = context
        return context

    test_providers = providers
    test_as_of = as_of
    monkeypatch.setattr(
        research_service, "build_research_context", build_with_test_sources,
    )
    class Handler(GetRouteMixin):
        def __init__(self):
            self.payload = None
            self.status_code = None

        def _runtime(self):
            return None

        def _json(self, payload, code=200):
            self.payload = payload
            self.status_code = code

    handler = Handler()
    handler._handle_research(SimpleNamespace(query="symbol=600519&llm=0"))
    return handler, captured


def test_research_route_delivers_full_provider_context(monkeypatch):
    from quant.data.research.base import ProviderResult
    from quant.services.research_context import ResearchProviders

    bars = [
        {
            "date": f"2026-01-{index + 1:02d}",
            "open": 100.0 + index,
            "high": 101.0 + index,
            "low": 99.0 + index,
            "close": 100.0 + index,
            "volume": 1_000_000,
        }
        for index in range(30)
    ]
    providers = ResearchProviders(
        bars=lambda _symbol, _start, _end: ProviderResult(
            status="ok", data=bars, observed_at="2026-01-30",
        ),
        news=lambda _symbol: ProviderResult(
            status="ok",
            data=[{"title": "profit growth", "published_at": "2026-01-30"}],
            observed_at="2026-01-30",
        ),
        fundamentals=lambda _symbol: ProviderResult(
            status="ok",
            data={"pe_ratio": 12.0, "roe": 18.0, "revenue_growth": 25.0},
            observed_at="2025-12-31",
        ),
        macro=lambda: ProviderResult(
            status="ok",
            data={"cpi_yoy": 1.0, "pmi": 51.0, "lpr_1y": 3.0,
                  "usd_cny": None},
            observed_at="2026-01",
        ),
    )

    handler, captured = _run_research_route(monkeypatch, providers)

    assert handler.status_code == 200
    assert handler.payload["ok"] is True
    assert handler.payload["backtest_config"]["strategy_type"] == "dual_ma"
    assert callable(captured["route_providers"].bars)
    context = captured["context"]
    assert context.news and context.fundamentals and context.macro
    assert context.factor_values["mom_20"] > 0
    assert all(
        item["status"] == "ok" for item in context.data_quality.values()
    )
    reports = {
        item["role"]: item for item in handler.payload["report"]["analyst_reports"]
    }
    assert "missing_news" not in reports["news"]["risks"]
    assert "missing_fundamentals" not in reports["fundamentals"]["risks"]
    assert "missing_macro" not in reports["macro"]["risks"]


def test_research_route_empty_evidence_returns_not_ready(monkeypatch):
    from quant.data.research.base import ProviderResult
    from quant.services.research_context import ResearchProviders

    providers = ResearchProviders(
        bars=lambda _symbol, _start, _end: ProviderResult(status="empty", data=[]),
        news=lambda _symbol: ProviderResult(status="empty", data=[]),
        fundamentals=lambda _symbol: ProviderResult(status="empty"),
        macro=lambda: ProviderResult(status="empty"),
    )

    handler, _ = _run_research_route(monkeypatch, providers)

    assert handler.status_code == 200
    assert handler.payload["ok"] is False
    assert handler.payload["status"] == "insufficient_evidence"
    assert handler.payload["reason"] == "not_ready"
    assert handler.payload["recommendation"] == "not_ready"
    assert handler.payload["backtest_config"] is None
    assert handler.payload["report"]["analyst_reports"] == []
    assert "dual_ma" not in str(handler.payload)
