"""quant_ml 只读适配器：有截面才激活，禁止当指令。"""
from __future__ import annotations

from quant.services.stock_research.adapters.quant_ml import project_quant_ml
from quant.services.stock_research.enrich_verdict import enrich_final_verdict
from quant.services.stock_research.evidence_projection import collect_stock_evidence
from quant.services.stock_research.routing import profile_stock, route_research
from quant.services.stock_research.schema import SKIP_REASONS


def test_project_quant_ml_ok_and_empty():
    ok = project_quant_ml(
        "600519",
        factor_values={"mom_20": 0.12, "rsi_14": 55.0, "vol_20": 0.02},
        data_quality={"factors": {"status": "ok", "observed_at": "2026-12-02"}},
    )
    assert ok["ok"] is True
    assert "mom_20" in ok["factors"]
    assert "非交易指令" in ok["disclaimer"]

    empty = project_quant_ml("600519", factor_values={}, data_quality={})
    assert empty["ok"] is False
    assert "缺失" in empty["gap"]


def test_route_activates_quant_ml_when_factors_ok():
    items = [
        {
            "evidence_id": "ev_bars",
            "asset_id": "bars.daily",
            "quality_status": "ok",
            "value": {},
        },
        {
            "evidence_id": "ev_f",
            "asset_id": "factors.snapshot",
            "quality_status": "ok",
            "value": {"factors": {"mom_20": 0.1}},
        },
    ]
    bundle = {
        "items": items,
        "by_asset": {i["asset_id"]: i["evidence_id"] for i in items},
        "data_gaps": [],
    }
    profile = profile_stock(bundle, theme_ctx={}, case={})
    routed = route_research(profile, bundle=bundle, case={})
    assert "quant_ml" in routed["activated_roles"]
    assert not any(
        s.get("role") == "quant_ml" for s in routed["skipped_roles"]
    )


def test_route_skips_quant_ml_without_factors():
    bundle = {"items": [], "by_asset": {}, "data_gaps": ["factors.snapshot"]}
    profile = profile_stock(bundle, theme_ctx={}, case={})
    routed = route_research(profile, bundle=bundle, case={})
    sk = [s for s in routed["skipped_roles"] if s.get("role") == "quant_ml"]
    assert sk
    assert sk[0]["skip_reason"] in SKIP_REASONS
    assert sk[0]["skip_reason"] == "DATA_UNAVAILABLE"


def test_evidence_and_enrich_include_quant_ml():
    from types import SimpleNamespace

    ctx = SimpleNamespace(
        bars=[{"date": "2026-12-02", "close": 11.0, "volume": 1e6}],
        news=[],
        fundamentals={},
        macro={},
        factor_values={"mom_20": 0.08, "rsi_14": 48.0},
        data_quality={"bars": {"status": "ok"}, "factors": {"status": "ok"}},
        theme_ctx={},
        case={},
    )
    qml = project_quant_ml(
        "600519",
        factor_values=ctx.factor_values,
        data_quality=ctx.data_quality,
    )
    bundle = collect_stock_evidence(
        "600519",
        as_of="2026-12-02",
        context=ctx,
        extras={"quant_ml": qml, "snapshot": {"current": 11.0}},
    )
    assert "factors.snapshot" in bundle["by_asset"]
    fv = enrich_final_verdict(
        {"facts": [], "headline": "中性观察"},
        evidence_bundle=bundle,
        quant_ml=qml,
    )
    texts = [
        (f.get("text") if isinstance(f, dict) else str(f))
        for f in fv.get("facts") or []
    ]
    assert any("因子" in t for t in texts)
