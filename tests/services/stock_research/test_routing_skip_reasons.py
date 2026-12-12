"""SIRE 浪 2：画像 / 路由 / skip_reason / 假说对账。"""
from __future__ import annotations

from quant.services.stock_research.conflicts import classify_conflicts
from quant.services.stock_research.routing import profile_stock, route_research
from quant.services.stock_research.schema import SKIP_REASONS, normalize_skip_reason
from quant.services.stock_research.stock_hypothesis import (
    draft_stock_hypothesis,
    reconcile_stock_hypothesis,
)


def _bundle(*, theme: bool = False, mf_ok: bool = True, val_ok: bool = False):
    items = [
        {
            "evidence_id": "ev_bars",
            "asset_id": "bars.daily",
            "quality_status": "ok",
            "value": {"last_close": 11.0},
        },
        {
            "evidence_id": "ev_snap",
            "asset_id": "snapshot.price",
            "quality_status": "ok",
            "value": {"current": 11.0, "ma20": 10.0, "dist_ma20": 0.1},
        },
        {
            "evidence_id": "ev_fund",
            "asset_id": "fundamentals.basic",
            "quality_status": "ok",
            "value": {"pe": 18.0},
        },
        {
            "evidence_id": "ev_mf",
            "asset_id": "capital.main_force",
            "quality_status": "ok" if mf_ok else "empty",
            "value": {"primary_behavior": "试探买入" if mf_ok else None},
        },
        {
            "evidence_id": "ev_val",
            "asset_id": "valuation.summary",
            "quality_status": "ok" if val_ok else "empty",
            "value": {},
        },
        {
            "evidence_id": "ev_theme",
            "asset_id": "theme.role",
            "quality_status": "ok" if theme else "empty",
            "value": {
                "applicable": theme,
                "skip_reason": None if theme else "NOT_APPLICABLE",
                "theme_name": "固态电池" if theme else "",
            },
        },
    ]
    by = {i["asset_id"]: i["evidence_id"] for i in items}
    return {"items": items, "by_asset": by, "data_gaps": []}


def test_skip_reason_enum_normalized():
    assert normalize_skip_reason("not_applicable") == "NOT_APPLICABLE"
    assert normalize_skip_reason("bogus") == "NOT_APPLICABLE"
    assert "DATA_UNAVAILABLE" in SKIP_REASONS


def test_profile_and_route_differ_by_theme():
    standalone = profile_stock(
        _bundle(theme=False, mf_ok=False),
        theme_ctx={},
        case={"case_type": "trend", "structure_role": "standalone", "questions": ["Q1"]},
        main_force={"ok": False, "gap": "主力行为数据缺失"},
        valuation={"ok": False, "gap": "估值缺失"},
    )
    themed = profile_stock(
        _bundle(theme=True, mf_ok=True, val_ok=True),
        theme_ctx={"theme_name": "固态电池", "structure_role": "leader", "rank": 1},
        case={
            "case_type": "theme_beta",
            "structure_role": "leader",
            "theme_label": "固态电池",
            "questions": ["龙头溢价能否持续？"],
        },
        main_force={"ok": True, "primary_behavior": "持续流入", "intent_flag": "NOT_REAL_INTENT"},
        valuation={"ok": True, "method": "valuation_run"},
    )
    assert standalone["summary_labels"]["market_role"] == "standalone"
    assert themed["summary_labels"]["market_role"] == "leader"
    assert themed["summary_labels"]["driver"] == "theme_driven"
    assert standalone["summary_labels"]["driver"] != themed["summary_labels"]["driver"]

    r1 = route_research(standalone, bundle=_bundle(theme=False, mf_ok=False), case={"questions": ["Q1"]})
    r2 = route_research(
        themed,
        bundle=_bundle(theme=True, mf_ok=True, val_ok=True),
        case={"questions": ["龙头溢价能否持续？"]},
    )
    assert "main_force" not in r1["activated_roles"]
    assert "main_force" in r2["activated_roles"]
    assert "valuation" in r2["activated_roles"]
    # skip_reason 全枚举
    for sk in r1["skipped_roles"] + r2["skipped_roles"]:
        assert sk["skip_reason"] in SKIP_REASONS
    assert r1["questions"] != r2["questions"] or r1["research_type"] != r2["research_type"]


def test_llm_budget_limit_skip():
    profile = profile_stock(_bundle(), theme_ctx={}, case={})
    routed = route_research(profile, bundle=_bundle(), llm_enabled=True, llm_budget=0)
    assert routed["llm_mode"] == "rule_only_budget_exceeded"
    assert any(
        s["skip_reason"] == "BUDGET_LIMIT" for s in routed["skipped_roles"]
    )


def test_conflict_classifier_types():
    rows = classify_conflicts(
        [{"a": "price", "b": "fundamentals", "detail": "price=positive vs fundamentals=negative"}],
        data_quality={"news": {"status": "stale"}, "macro": {"status": "empty"}},
    )
    types = {r["type"] for r in rows}
    assert "fact" in types
    assert "time" in types
    assert "data_source" in types
    hard = [r for r in rows if r["severity_level"] == "hard"]
    assert hard


def test_hypothesis_reconcile_invalidates_on_ma20_break():
    hyp = draft_stock_hypothesis(
        "600519",
        thesis="价格站上MA20",
        invalidation="收盘跌破MA20",
        snapshot={"current": 11.0, "ma20": 10.0, "vol_ratio": 1.2},
    )
    assert hyp["status"] == "PENDING"
    # 跌破
    out = reconcile_stock_hypothesis(
        hyp,
        bars=[
            {"date": "2026-12-01", "close": 11.0},
            {"date": "2026-12-02", "close": 9.5},
        ],
    )
    assert out["status"] == "INVALIDATED"
    assert out["reconcile"]["checks"]
    # 未跌破
    hold = reconcile_stock_hypothesis(
        hyp,
        bars=[{"date": "2026-12-02", "close": 10.5}],
    )
    assert hold["status"] in ("SUPPORTED", "PARTIALLY_SUPPORTED", "PENDING")
