"""适配器角色卡填充 + 题材摘要回写。"""
from __future__ import annotations

from quant.services.stock_research.enrich_verdict import enrich_final_verdict
from quant.services.stock_research.routing import (
    fill_adapter_role_cards,
    profile_stock,
    route_research,
)


def _bundle_with_adapters():
    items = [
        {"evidence_id": "ev_bars", "asset_id": "bars.daily", "quality_status": "ok", "value": {}},
        {
            "evidence_id": "ev_snap",
            "asset_id": "snapshot.price",
            "quality_status": "ok",
            "value": {"current": 11.0, "ma20": 10.0, "dist_ma20": 0.1},
        },
        {
            "evidence_id": "ev_mf",
            "asset_id": "capital.main_force",
            "quality_status": "ok",
            "value": {"primary_behavior": "试探买入", "ok": True},
        },
        {
            "evidence_id": "ev_val",
            "asset_id": "valuation.summary",
            "quality_status": "ok",
            "value": {"pe": 12.0},
        },
        {
            "evidence_id": "ev_f",
            "asset_id": "factors.snapshot",
            "quality_status": "ok",
            "value": {"factors": {"mom_20": 0.1}},
        },
        {
            "evidence_id": "ev_theme",
            "asset_id": "theme.role",
            "quality_status": "ok",
            "value": {"applicable": True, "theme_name": "固态电池"},
        },
    ]
    return {
        "items": items,
        "by_asset": {i["asset_id"]: i["evidence_id"] for i in items},
        "data_gaps": [],
    }


def test_fill_adapter_role_cards_writes_conclusions():
    bundle = _bundle_with_adapters()
    profile = profile_stock(
        bundle,
        theme_ctx={"theme_name": "固态电池", "structure_role": "leader", "rank": 1},
        case={"case_type": "theme_beta", "structure_role": "leader"},
        main_force={"ok": True, "primary_behavior": "试探买入", "confidence": "中"},
        valuation={"ok": True, "method": "fundamentals_basic", "pe": 12.0},
    )
    routed = route_research(profile, bundle=bundle, case={})
    filled = fill_adapter_role_cards(
        routed,
        main_force={
            "ok": True,
            "primary_behavior": "试探买入",
            "confidence": "中",
            "summary": "短线试探",
        },
        valuation={"ok": True, "method": "fundamentals_basic", "pe": 12.0, "pb": 1.5},
        quant_ml={"ok": True, "summary": "因子 mom_20=0.1"},
        snapshot={"current": 11.0, "ma20": 10.0},
    )
    by_role = {c["role"]: c for c in filled["role_cards"] if isinstance(c, dict)}
    assert "试探买入" in by_role["main_force"]["core_conclusion"]
    assert "NOT_REAL_INTENT" in by_role["main_force"]["uncertainty"]
    assert "PE" in by_role["valuation"]["core_conclusion"]
    assert "非指令" in by_role["quant_ml"]["core_conclusion"]
    assert by_role["market"].get("core_conclusion")


def test_theme_summary_written_when_theme_present():
    fv = enrich_final_verdict(
        {"facts": [{"text": "现价 11.00", "evidence_id": "ev_p"}]},
        evidence_bundle={
            "by_asset": {"theme.role": "ev_theme", "snapshot.price": "ev_p"},
        },
        theme_ctx={
            "theme_name": "固态电池",
            "structure_role": "leader",
            "rank": 2,
            "lifecycle": "升温",
        },
        snapshot={"current": 11.0},
    )
    assert fv.get("theme_summary", {}).get("theme_name") == "固态电池"
    assert any("题材" in (f.get("text") or "") for f in fv["facts"] if isinstance(f, dict))
    assert "theme_skip_reason" not in fv
