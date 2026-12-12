"""统一个股研究档案：状态分类与聚合壳。"""
from __future__ import annotations

from quant.services.stock_dossier import (
    RESEARCH_STATUSES,
    _classify_research_status,
    build_stock_dossier,
    build_stock_profile,
)


def test_research_statuses_cover_scheme():
    for name in ("重点研究", "候选观察", "等待确认", "风险观察", "排除"):
        assert name in RESEARCH_STATUSES


def test_classify_exclude_on_veto():
    st, reason = _classify_research_status(
        candidate={"candidate_status": "EXCLUDE", "candidate_channel": "TREND"},
        risk_level=None,
        on_ladder=False,
        zt_n=0,
    )
    assert st == "排除"
    assert reason


def test_classify_watch_on_channel():
    st, _ = _classify_research_status(
        candidate={"candidate_status": "WATCH", "candidate_channel": "LIMITUP"},
        risk_level=None,
        on_ladder=False,
        zt_n=0,
    )
    assert st == "候选观察"


def test_build_dossier_invalid_code():
    out = build_stock_dossier("12")
    assert out.get("ok") is False


def test_build_profile_with_fake_bars(monkeypatch):
    bars = [
        {"date": f"2026-01-{i:02d}", "close": 10 + i * 0.1, "volume": 1000}
        for i in range(1, 26)
    ]

    monkeypatch.setattr(
        "quant.services.stock_dossier._load_theme_base",
        lambda code: {
            "ok": True,
            "code": code,
            "name": "测试股",
            "market": "sh",
            "tdx_concepts": [{"kind": "GN", "name": "测试题材"}],
            "zt_history": [{"date": "2026-01-20", "lbts": 1}],
            "on_ladder": None,
        },
    )
    monkeypatch.setattr(
        "quant.services.stock_dossier._load_v2_candidate_via_app",
        lambda app, code: None,
    )
    monkeypatch.setattr(
        "quant.services.stock_dossier._load_valuation_latest",
        lambda code: None,
    )
    monkeypatch.setattr(
        "quant.services.stock_dossier._fundamentals_snapshot",
        lambda code: {"status": "empty", "data": None, "version": "test"},
    )
    monkeypatch.setattr(
        "quant.analysis.main_force_behavior.analyze_main_force_behavior",
        lambda code, **kwargs: {
            "ok": True,
            "status": "ok",
            "primary_behavior": "观望",
            "confidence": "低",
            "summary": "单测桩",
            "intent_flag": "NOT_REAL_INTENT",
            "timeframes": {},
            "version": "main_force_behavior_v1",
        },
    )

    dossier = build_stock_dossier("600519", bars_fn=lambda _c: bars)
    assert dossier["ok"] is True
    assert dossier["profile"]["code"] == "600519"
    assert dossier["profile"]["research_status"] in RESEARCH_STATUSES
    assert "technical" in dossier["dimensions"]
    assert dossier["dimensions"]["technical"]["status"] == "ok"
    assert dossier["dimensions"]["capital"]["main_force_behavior"]["primary_behavior"] == "观望"
    assert dossier["disclaimer"]

    profile = build_stock_profile("600519", bars_fn=lambda _c: bars)
    assert profile["ok"] is True
    assert "dimension_status" in profile
