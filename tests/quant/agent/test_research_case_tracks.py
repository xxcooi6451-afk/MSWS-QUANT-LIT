"""Contracts for ResearchCase identity + track synthesis."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from quant.agent.case import build_research_case
from quant.agent.engine import ResearchEngine
from quant.agent.roles.base import AnalystReport, ResearchContext
from quant.agent.roles.fundamentals import FundamentalsAnalyst
from quant.agent.roles.macro import MacroAnalyst
from quant.agent.roles.market_analyst import MarketAnalyst
from quant.agent.roles.news import NewsAnalyst, classify_event
from quant.agent.roles.risk import RiskAnalyst
from quant.agent.tracks import (
    TrackConclusion,
    build_tracks,
    detect_conflicts,
    manager_synthesis,
)
from quant.analysis.research_verify import (
    calibrate_role_weights,
    draft_hypothesis_from_report,
)


def test_classify_event_taxonomy():
    assert classify_event("公司发布业绩预增公告") == "earnings"
    assert classify_event("控股股东拟减持不超过2%") == "shareholder"
    assert classify_event("普通标题") == "other"


def test_case_theme_beta_from_theme_ctx():
    case = build_research_case(
        "600519",
        theme_ctx={"theme_name": "半导体", "role_zh": "龙头", "lifecycle": "ferment"},
        bars=[{"close": 100 + i} for i in range(30)],
    )
    assert case.case_type == "theme_beta"
    assert case.structure_role == "leader"
    assert case.theme_label == "半导体"
    assert case.role_weights["market"] > 0
    assert case.holding_horizon_days >= 1


def test_case_follower_downweights_fundamentals():
    leader = build_research_case(
        "1",
        theme_ctx={"theme_name": "机器人", "structure_role": "leader"},
        bars=[{"close": 10}] * 25,
    )
    follower = build_research_case(
        "2",
        theme_ctx={"theme_name": "机器人", "structure_role": "follower"},
        bars=[{"close": 10}] * 25,
    )
    assert follower.structure_role == "follower"
    assert follower.role_weights["fundamentals"] <= leader.role_weights["fundamentals"]


def test_case_event_pressure_requires_two_classified_news_items():
    case = build_research_case(
        "600519",
        news=[
            {"title": "公司发布业绩预增公告"},
            {"title": "控股股东拟减持不超过2%"},
        ],
    )

    assert case.case_type == "event"


@pytest.mark.parametrize(
    ("pe_ratio", "expected"),
    [(None, "risk_off"), (15.0, "mean_revert"), (50.0, "risk_off")],
)
def test_case_near_low_respects_valuation_guard(pe_ratio, expected):
    bars = [{"close": 100}] + [{"close": 1}] * 19
    bars += [{"close": value} for value in (1, 2, 3, 4, 5)]

    case = build_research_case(
        "600519",
        bars=bars,
        fundamentals={"pe_ratio": pe_ratio},
    )

    assert case.case_type == expected


def test_case_defaults_to_mean_revert_without_evidence():
    case = build_research_case("600519")

    assert case.case_type == "mean_revert"
    assert case.structure_role == "standalone"
    assert case.theme_label == ""


def test_case_follower_without_theme_rejects_mean_revert_narrative():
    case = build_research_case(
        "600519",
        theme_ctx={"structure_role": "follower"},
    )

    assert case.case_type == "risk_off"
    assert case.structure_role == "follower"


def test_case_trend_from_price_hints():
    case = build_research_case(
        "600519",
        bars=[{"close": value} for value in range(1, 26)],
    )

    assert case.case_type == "trend"


def test_tracks_conflict_and_manager():
    reports = [
        AnalystReport(
            role="market",
            summary="up",
            confidence=0.8,
            signals=["short_term_uptrend", "positive"],
        ),
        AnalystReport(
            role="risk", summary="ok", confidence=0.7, signals=["low_volatility"]
        ),
        AnalystReport(
            role="fundamentals",
            summary="rich",
            confidence=0.6,
            signals=["overvalued_high_pe"],
            risks=["valuation_risk"],
        ),
        AnalystReport(
            role="news",
            summary="bad",
            confidence=0.5,
            signals=["negative_news_sentiment"],
        ),
        AnalystReport(
            role="macro",
            summary="ok",
            confidence=0.5,
            signals=["manufacturing_expansion"],
        ),
    ]
    tracks = build_tracks(
        reports,
        role_weights={
            "market": 0.3,
            "risk": 0.2,
            "fundamentals": 0.2,
            "news": 0.2,
            "macro": 0.1,
        },
    )
    assert "price" in tracks and "event" in tracks
    conflicts = detect_conflicts(tracks)
    syn = manager_synthesis(
        tracks,
        case={"case_type": "trend", "holding_horizon_days": 5, "kill_criteria": "x"},
    )
    assert "hypothesis" in syn
    assert syn["hypothesis"]["horizon_days"] == 5
    assert "position_envelope" in syn
    assert isinstance(conflicts, list)


def test_manager_synthesis_scales_confidence_and_stance_for_missing_bars():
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


def test_manager_synthesis_builds_initial_envelope_before_playbook(monkeypatch):
    captured = {}
    playbook = SimpleNamespace(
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

    def fake_build(symbol, **kwargs):
        captured["symbol"] = symbol
        captured.update(kwargs)
        return playbook

    monkeypatch.setattr(
        "quant.agent.strategy_playbook.build_strategy_playbook", fake_build,
    )
    tracks = {
        "price": TrackConclusion(
            track="price",
            stance="positive",
            confidence=0.8,
            weight=1.0,
            roles=["market", "risk"],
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
    )

    assert captured["symbol"] == "600519"
    assert captured["position_envelope"] == {
        "max_position_pct": 0.05,
        "holding_horizon_days": 3,
        "kill_criteria": "退潮",
    }
    assert synthesis["position_envelope"]["action"] == "watch"
    assert synthesis["position_envelope"]["tradeable"] is False


def test_manager_synthesis_preserves_narrative_and_counters(monkeypatch):
    playbook = SimpleNamespace(
        max_position_pct=0.05,
        holding_horizon_days=5,
        kill_criteria="x",
        tradeable=False,
        action="watch",
        size_mult=0.0,
        eligibility={},
        execution={},
        research_scale={},
        one_day_tour=False,
        universe=["600519"],
        to_dict=lambda: {"action": "watch"},
    )
    monkeypatch.setattr(
        "quant.agent.strategy_playbook.build_strategy_playbook",
        lambda *_args, **_kwargs: playbook,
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
        case={"case_type": "trend", "structure_role": "core"},
        debate_rounds=2,
    )

    assert synthesis["bull_case"].startswith("price偏多")
    assert synthesis["bear_case"].startswith("event偏空")
    assert "身份=trend/core" in synthesis["base_case"]
    assert "冲突=1组" in synthesis["base_case"]
    assert synthesis["debate_rounds_completed"] == 2
    assert synthesis["analyst_count"] == 3
    assert synthesis["bull_signals"] == 1
    assert synthesis["bear_signals"] == 1
    assert synthesis["risk_count"] == 1
    assert synthesis["symbol_hint"] == "trend"
    assert "final_verdict" in synthesis
    assert "stock_snapshot" in synthesis


def test_manager_synthesis_binds_kill_and_snapshot_to_price_evidence(monkeypatch):
    playbook = SimpleNamespace(
        max_position_pct=0.05,
        holding_horizon_days=5,
        kill_criteria="",
        tradeable=False,
        action="watch",
        size_mult=0.0,
        eligibility={},
        execution={},
        research_scale={},
        one_day_tour=False,
        universe=["600519"],
        to_dict=lambda: {"action": "watch"},
    )
    monkeypatch.setattr(
        "quant.agent.strategy_playbook.build_strategy_playbook",
        lambda *_args, **_kwargs: playbook,
    )
    tracks = {
        "price": TrackConclusion(
            track="price",
            stance="negative",
            confidence=0.8,
            weight=0.7,
            summary="判断：短线走弱。依据：现价低于均线",
            roles=["market"],
            evidence={
                "current": 100.0,
                "ma20": 105.0,
                "ret5": -0.03,
                "vol_ratio": 1.8,
            },
        ),
        "fundamentals": TrackConclusion(
            track="fundamentals",
            stance="positive",
            confidence=0.6,
            weight=0.3,
            roles=["fundamentals"],
            evidence={"pe": 18.5},
        ),
    }
    synthesis = manager_synthesis(
        tracks,
        case={"case_type": "trend", "structure_role": "standalone",
              "kill_criteria": "跌破近 20 日均线且放量"},
        symbol="600519",
    )
    snap = synthesis["stock_snapshot"]
    assert snap["current"] == 100.0
    assert snap["ma20"] == 105.0
    assert snap["pe"] == 18.5
    kill = synthesis["hypothesis"]["kill"]
    assert "MA20=105.00" in kill
    assert "量比" in kill
    assert "现价100.00" in synthesis["base_case"]
    assert "PE=18.5" in synthesis["base_case"]
    fv = synthesis["final_verdict"]
    assert fv["facts"]
    assert any("现价" in f for f in fv["facts"])
    assert "MA20" in fv["kill"]


def test_engine_emits_case_tracks_hypothesis():
    bars = [{"date": f"2026-01-{i + 1:02d}", "close": 100 + i * 0.5} for i in range(30)]
    ctx = ResearchContext(
        symbol="600519",
        bars=bars,
        news=[{"title": "公司中标大额订单"}],
        fundamentals={
            "pe_ratio": 20,
            "pb_ratio": 5,
            "roe": 18,
            "revenue_growth": 10,
            "debt_to_equity": 30,
        },
        macro={"cpi_yoy": 0.5, "pmi": 50.2, "lpr_1y": 3.0},
        factor_values={"mom_20": 0.1},
        case=build_research_case(
            "600519",
            theme_ctx={"theme_name": "白酒", "role_zh": "中军"},
            bars=bars,
            news=[{"title": "公司中标大额订单"}],
            fundamentals={"pe_ratio": 20, "pb_ratio": 5, "roe": 18},
        ).to_dict(),
        theme_ctx={"theme_name": "白酒", "role_zh": "中军"},
    )
    engine = ResearchEngine(
        analysts=[
            MarketAnalyst(),
            FundamentalsAnalyst(),
            NewsAnalyst(),
            MacroAnalyst(),
            RiskAnalyst(),
        ],
        debate_rounds=0,
    )
    report = engine.research(ctx)
    assert report.status == "ready"
    assert report.case.get("case_type")
    assert report.tracks
    assert report.hypothesis.get("horizon_days")
    assert report.recommendation in (
        "positive",
        "negative",
        "neutral",
        "conflict",
        "not_ready",
    )


def test_hypothesis_draft_and_calibrate():
    draft = draft_hypothesis_from_report(
        symbol="600519",
        recommendation="positive",
        confidence=0.7,
        case={
            "case_type": "theme_beta",
            "theme_label": "半导体",
            "holding_horizon_days": 3,
            "kill_criteria": "退潮",
        },
        synthesis={
            "hypothesis": {"metric": "vs_theme_proxy", "track": "research_theme_beta"},
            "tracks": {"price": {"stance": "positive"}},
        },
    )
    assert draft["metric"] == "next_close_premium"  # coerced to store-compatible
    assert draft["track"].startswith("research")
    assert draft["universe"] == ["600519"]

    rows = [
        {
            "meta": {
                "source": "research",
                "track": "research_trend",
                "case_type": "trend",
            },
            "result": {"hit_rate": 0.7 if i % 2 == 0 else 0.8},
        }
        for i in range(6)
    ]
    cal = calibrate_role_weights(rows, min_n=5)
    assert cal["ok"]
    assert "trend" in cal["calibrated"]


def test_draft_hypothesis_defaults_and_track_stances():
    draft = draft_hypothesis_from_report(
        symbol="600519",
        recommendation="positive",
        confidence=0.7,
        case={
            "case_type": "theme_beta",
            "theme_label": "半导体",
            "structure_role": "leader",
            "holding_horizon_days": 3,
            "kill_criteria": "退潮",
        },
        synthesis={
            "position_envelope": {"max_position_pct": 0.1},
            "conflicts": [{"name": "方向"}],
            "tracks": {
                "price": {"stance": "positive"},
                "event": {"stance": "negative"},
            },
        },
    )

    assert draft["theme_id"] == "半导体"
    assert draft["theme_name"] == "半导体"
    assert draft["universe"] == ["600519"]
    assert draft["metric"] == "next_close_premium"
    assert draft["track"] == "research_theme_beta"
    assert draft["meta"]["horizon_days"] == 3
    assert draft["meta"]["kill"] == "退潮"
    assert draft["meta"]["tracks"] == {
        "price": "positive", "event": "negative",
    }


def test_calibrate_skips_missing_hits_and_insufficient_samples():
    rows = [
        {"meta": {"source": "other", "track": "other", "case_type": "trend"},
         "result": {"hit_rate": 1.0}},
        {"meta": {"source": "research", "track": "research_trend"},
         "result": {}},
        {"meta": {"source": "research", "track": "research_event", "case_type": "event"},
         "result": {"hit": True}},
    ]

    calibrated = calibrate_role_weights(rows, min_n=2)

    assert calibrated["n_cases"] == 1
    assert calibrated["raw_counts"] == {"event": 1}
    assert calibrated["calibrated"] == {}
    assert calibrated["notes"] == ["event: n=1 < 2 跳过"]


def test_calibrate_low_and_high_hit_paths():
    rows = []
    for case_type, hit_rate in (("trend", 0.0), ("event", 1.0)):
        rows.extend(
            {
                "meta": {"source": "research", "case_type": case_type},
                "result": {"hit_rate": hit_rate},
            }
            for _ in range(5)
        )

    calibrated = calibrate_role_weights(
        rows,
        base_weights={
            "market": 0.4,
            "risk": 0.2,
            "news": 0.2,
            "fundamentals": 0.1,
            "macro": 0.1,
        },
    )

    low = calibrated["calibrated"]["trend"]
    high = calibrated["calibrated"]["event"]
    assert sum(low.values()) == pytest.approx(1.0, abs=0.003)
    assert sum(high.values()) == pytest.approx(1.0, abs=0.003)
    assert high["market"] > low["market"]
    assert any("shrink to uniform" in note for note in calibrated["notes"])
    assert any("boost market" in note for note in calibrated["notes"])
