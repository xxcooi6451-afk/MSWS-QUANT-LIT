"""SIRE 浪 1：证据投影与结论 enrichment 契约。"""
from __future__ import annotations

from types import SimpleNamespace

from quant.services.stock_research.asset_catalog import ASSET_CATALOG, list_assets
from quant.services.stock_research.enrich_verdict import enrich_final_verdict
from quant.services.stock_research.evidence_projection import (
    bundle_summary,
    collect_stock_evidence,
)
from quant.services.stock_research.flags import sire_flag


def _ctx(**kwargs):
    base = {
        "bars": [
            {"date": "2026-12-01", "open": 10, "high": 11, "low": 9.5, "close": 10.5, "volume": 1e6},
            {"date": "2026-12-02", "open": 10.5, "high": 11.2, "low": 10.2, "close": 11.0, "volume": 1.2e6},
        ],
        "news": [{"title": "x", "published_at": "2026-12-01"}],
        "fundamentals": {"pe": 18.5, "pb": 2.1, "roe": 0.12, "report_date": "2026-09-30"},
        "macro": {"date": "2026-12-01", "cpi": 0.2},
        "factor_values": {},
        "data_quality": {
            "bars": {"status": "ok", "observed_at": "2026-12-02"},
            "news": {"status": "ok", "observed_at": "2026-12-01"},
            "fundamentals": {"status": "ok", "observed_at": "2026-09-30"},
            "macro": {"status": "ok", "observed_at": "2026-12-01"},
            "factors": {"status": "empty"},
        },
        "theme_ctx": {},
        "case": {"case_type": "standalone"},
    }
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_asset_catalog_has_core_items():
    assert 10 <= len(ASSET_CATALOG) <= 12
    assert len(list_assets()) == len(ASSET_CATALOG)
    assert "bars.daily" in ASSET_CATALOG
    assert "capital.main_force" in ASSET_CATALOG
    assert "factors.snapshot" in ASSET_CATALOG


def test_collect_stock_evidence_projects_core_assets():
    bundle = collect_stock_evidence(
        "600519",
        as_of="2026-12-02",
        context=_ctx(),
        extras={
            "snapshot": {"current": 11.0, "ma20": 10.2, "vol_ratio": 1.3},
            "main_force": {
                "ok": True,
                "primary_behavior": "试探买入",
                "confidence": "中",
                "intent_flag": "NOT_REAL_INTENT",
            },
            "valuation": {
                "ok": True,
                "method": "fundamentals_basic",
                "pe": 18.5,
                "summary": {"pe": 18.5},
                "source_module": "research_context.fundamentals",
            },
        },
    )
    assert bundle["schema_version"]
    assert bundle["symbol"] == "600519"
    assert bundle["item_count"] >= 8
    by = bundle["by_asset"]
    assert "bars.daily" in by
    assert "snapshot.price" in by
    assert "capital.main_force" in by
    assert "valuation.summary" in by
    # 无题材 → theme.role 记为空缺口
    assert "theme.role" in bundle["data_gaps"] or any(
        i.get("asset_id") == "theme.role"
        and (i.get("value") or {}).get("skip_reason") == "NOT_APPLICABLE"
        for i in bundle["items"]
    )


def test_bundle_summary_truncates():
    bundle = collect_stock_evidence("000001", context=_ctx())
    summary = bundle_summary(bundle, max_items=3)
    assert summary["item_count"] == bundle["item_count"]
    assert len(summary["items"]) <= 3


def test_enrich_final_verdict_adds_main_force_and_gaps():
    verdict = {
        "headline": "中性观察",
        "facts": ["现价 11.00", "MA20 10.20"],
        "tradeable": False,
    }
    bundle = collect_stock_evidence(
        "600519",
        context=_ctx(),
        extras={
            "snapshot": {"current": 11.0, "ma20": 10.2},
            "main_force": {
                "ok": True,
                "primary_behavior": "高位震荡",
                "confidence": "中",
                "intent_flag": "NOT_REAL_INTENT",
            },
            "valuation": {"ok": False, "gap": "估值缺失"},
        },
    )
    out = enrich_final_verdict(
        verdict,
        evidence_bundle=bundle,
        main_force={
            "ok": True,
            "primary_behavior": "高位震荡",
            "confidence": "中",
            "intent_flag": "NOT_REAL_INTENT",
        },
        valuation={"ok": False, "gap": "估值缺失"},
        theme_ctx={},
        snapshot={"current": 11.0},
    )
    texts = [f["text"] if isinstance(f, dict) else f for f in out["facts"]]
    assert any("主力行为" in t for t in texts)
    assert out.get("intent_flag") == "NOT_REAL_INTENT"
    assert "估值缺失" in (out.get("data_gaps") or [])
    assert out.get("theme_skip_reason") == "NOT_APPLICABLE"
    # 价格事实应挂 evidence_id
    price_facts = [f for f in out["facts"] if isinstance(f, dict) and "现价" in f["text"]]
    assert price_facts
    assert price_facts[0].get("evidence_id")


def test_sire_flags_default_on(monkeypatch):
    monkeypatch.delenv("SIRE_EVIDENCE_PROJECTION", raising=False)
    assert sire_flag("SIRE_EVIDENCE_PROJECTION") is True
    monkeypatch.setenv("SIRE_EVIDENCE_PROJECTION", "0")
    assert sire_flag("SIRE_EVIDENCE_PROJECTION") is False
