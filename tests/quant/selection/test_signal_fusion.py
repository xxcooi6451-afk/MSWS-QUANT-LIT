"""Decision-fusion tests for plan 4.3 (multi-role + factor + ML)."""
from __future__ import annotations

import pytest

from quant.selection.signal_fusion import (
    DecisionBundle,
    SignalSource,
    fuse_decision,
    fuse_signals,
    signals_from_analyst_reports,
    signals_from_score_map,
)


def _report(role: str, signals=(), summary="", confidence=0.8, data=None, risks=()):
    return {
        "role": role,
        "signals": list(signals),
        "summary": summary,
        "confidence": confidence,
        "data": dict(data or {}),
        "risks": list(risks),
    }


# -- signal construction -----------------------------------------------------


def test_keyword_inference_direction_and_detail():
    sources = signals_from_analyst_reports(
        [
            _report("market", ["uptrend", "strong"], summary="momentum building"),
            _report("news", ["downgrade", "negative"], summary="weak guidance"),
        ]
    )
    by_name = {s.name: s for s in sources}
    assert by_name["market"].score > 0
    assert by_name["news"].score < 0
    assert "bull=" in by_name["market"].detail


def test_explicit_score_wins_over_keywords():
    report = _report("market", ["uptrend"], data={"score": -0.4})
    source = signals_from_analyst_reports([report])[0]
    assert source.score == pytest.approx(-0.4)


def test_risk_report_with_only_risks_is_mild_negative():
    source = signals_from_analyst_reports(
        [_report("risk", risks=["high_volatility"], confidence=0.5)]
    )[0]
    assert source.score == pytest.approx(-0.3)


def test_scores_are_clamped_to_unit_range():
    source = signals_from_analyst_reports(
        [_report("market", data={"score": 5.0})]
    )[0]
    assert source.score == 1.0
    assert 0.0 <= source.confidence <= 1.0


def test_cross_sectional_score_map_normalizes():
    scores = {"A": 3.0, "B": 0.0, "C": -3.0}
    top = signals_from_score_map(scores, name="factor", weight=0.3, symbol="A")
    bottom = signals_from_score_map(scores, name="factor", weight=0.3, symbol="C")
    assert top.score > 0.5 and bottom.score < -0.5

    flat = signals_from_score_map(
        {"A": 1.0, "B": 1.0}, name="factor", weight=0.3, symbol="A"
    )
    assert flat.score == 0.0


# -- fusion ------------------------------------------------------------------


def test_aligned_signals_produce_buy_with_provenance():
    sources = [
        SignalSource("market", 0.8, 0.25, 0.9),
        SignalSource("fundamentals", 0.6, 0.20, 0.8),
    ]
    bundle = fuse_signals("600519", sources)
    assert bundle.action == "buy"
    assert bundle.score > 0
    assert bundle.confidence > 0
    assert bundle.sources == ["market", "fundamentals"]
    assert sum(c.contribution for c in bundle.contributions) == pytest.approx(
        bundle.score, abs=1e-6
    )
    payload = bundle.to_dict()
    assert payload["contributions"][0]["weight"] == pytest.approx(0.25)
    assert payload["conflicts"] == []


def test_conflicting_signals_are_annotated_and_lower_confidence():
    aligned = fuse_signals(
        "X",
        [SignalSource("market", 0.8, 0.25, 0.9), SignalSource("news", 0.7, 0.25, 0.9)],
    )
    conflicting = fuse_signals(
        "X",
        [SignalSource("market", 0.8, 0.25, 0.9), SignalSource("risk", -0.8, 0.25, 0.9)],
    )
    assert conflicting.conflicts
    assert any("market" in c and "risk" in c for c in conflicting.conflicts)
    assert conflicting.confidence < aligned.confidence
    assert conflicting.dispersion > aligned.dispersion


def test_risk_veto_overrides_bullish_consensus():
    sources = [
        SignalSource("market", 0.9, 0.25, 1.0),
        SignalSource("fundamentals", 0.7, 0.20, 1.0),
        SignalSource("risk", -0.9, 0.20, 1.0, veto=True),
    ]
    bundle = fuse_signals("600519", sources)
    assert bundle.action == "avoid"
    assert any("risk veto" in note for note in bundle.notes)


def test_balanced_signals_hold():
    sources = [
        SignalSource("market", 0.5, 0.25, 1.0),
        SignalSource("risk", -0.5, 0.20, 1.0),
    ]
    bundle = fuse_signals("X", sources)
    assert bundle.action == "hold"
    assert abs(bundle.score) < 0.2


def test_zero_weight_sources_are_ignored():
    sources = [
        SignalSource("market", 0.9, 0.0, 1.0),
        SignalSource("news", 0.0, 0.0, 1.0),
    ]
    bundle = fuse_signals("X", sources)
    assert bundle.action == "hold"
    assert bundle.notes == ["no_signal"]


def test_empty_input_returns_neutral_bundle():
    bundle = fuse_signals("X", [])
    assert isinstance(bundle, DecisionBundle)
    assert bundle.score == 0.0 and bundle.confidence == 0.0
    assert bundle.action == "hold"
    assert "no_signal" in bundle.notes


# -- end to end --------------------------------------------------------------


def test_fuse_decision_combines_all_sources():
    reports = [
        _report("market", ["uptrend"], summary="strong trend", confidence=0.9),
        _report("fundamentals", data={"score": 0.5}, summary="cheap", confidence=0.7),
        _report("risk", data={"score": -0.2}, summary="moderate risk", confidence=0.6),
    ]
    factor_scores = {"600519": 2.0, "000001": 0.0, "600036": -2.0}
    ml_scores = {"600519": 0.9, "000001": 0.1, "600036": -0.9}

    bundle = fuse_decision(
        "600519",
        analyst_reports=reports,
        factor_scores=factor_scores,
        ml_scores=ml_scores,
    )
    assert set(bundle.sources) == {"market", "fundamentals", "risk", "factor", "ml"}
    payload = bundle.to_dict()
    assert payload["symbol"] == "600519"
    assert all("weight" in c and "confidence" in c for c in payload["contributions"])
    assert isinstance(payload["conflicts"], list)


def test_external_weights_shift_the_decision():
    factor = {"A": 3.0, "B": -3.0}
    ml = {"A": -3.0, "B": 3.0}
    heavy_factor = fuse_decision(
        "A",
        factor_scores=factor,
        ml_scores=ml,
        external_weights={"factor": 0.9, "ml": 0.05},
    )
    heavy_ml = fuse_decision(
        "A",
        factor_scores=factor,
        ml_scores=ml,
        external_weights={"factor": 0.05, "ml": 0.9},
    )
    assert heavy_factor.score > 0 > heavy_ml.score
    assert heavy_factor.conflicts  # factor vs ML disagree


def test_fuse_research_report_from_real_agents():
    from quant.agent.engine import ResearchEngine
    from quant.agent.fusion import fuse_research_report
    from quant.agent.roles import MarketAnalyst, ResearchContext, RiskAnalyst

    closes = [10.0 + index * 0.1 for index in range(40)]
    bars = [
        {"close": value, "high": value * 1.01, "low": value * 0.99, "volume": 1000}
        for value in closes
    ]
    context = ResearchContext(symbol="600519", bars=bars)
    report = ResearchEngine(
        [MarketAnalyst(), RiskAnalyst()], debate_rounds=0
    ).research(context)
    assert report.symbol == "600519"
    assert report.analyst_reports

    bundle = fuse_research_report(
        report,
        factor_scores={"600519": 2.0, "000001": -2.0},
        ml_scores={"600519": 0.8, "000001": -0.8},
    )
    assert bundle.symbol == "600519"
    assert {"market", "risk", "factor", "ml"}.issubset(set(bundle.sources))
    payload = bundle.to_dict()
    assert payload["contributions"]
    assert all("weight" in item for item in payload["contributions"])
