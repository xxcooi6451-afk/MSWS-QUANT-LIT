"""Tests for company profile (C7) and quality→PE downgrade (C6-3)."""
from __future__ import annotations

from quant.valuation.models import run_pe_scenarios
from quant.valuation.profile import build_company_profile, gate_valuations
from quant.valuation.quality import apply_quality_to_pe, evaluate_financial_quality


def test_profile_high_debt_alone_is_not_cyclical():
    profile = build_company_profile(
        {
            "debt_to_asset": 70.0,
            "roe": 10.0,
            "revenue_growth": 3.0,
            "inventory_days": 40.0,
            "gross_margin_pct": 35.0,
            "fixed_asset_pct": 20.0,
        }
    )
    assert profile["primary"] != "强周期型"
    assert profile["dimensions"]["industry_attr"] == "稳定消费制造"
    assert "高杠杆" in profile["tags"]
    assert "dimensions" in profile
    assert profile["confidence"] > 0
    assert profile["evidence"]
    assert profile["applicable_models"]
    assert "CYCLE_PE" in profile["inapplicable_models"]


def test_profile_inventory_and_gross_marks_cyclical():
    profile = build_company_profile(
        {
            "inventory_days": 150.0,
            "gross_margin_pct": 18.0,
            "roe": 8.0,
            "revenue_growth": 2.0,
            "debt_to_asset": 40.0,
        }
    )
    assert profile["primary"] == "强周期型"
    assert profile["dimensions"]["industry_attr"] == "周期制造"
    assert "CYCLE_PE" in profile["applicable_models"]


def test_gate_valuations_disables_inapplicable():
    profile = {
        "primary": "稳定成熟型",
        "inapplicable_models": ["CYCLE_PE", "PROFIT_CAP_PROXY"],
    }
    vals = {
        "PE": {"status": "PASS", "applicability": "A"},
        "CYCLE_PE": {"status": "PASS", "applicability": "A"},
        "DCF": {"status": "PROXY", "model_code": "PROFIT_CAP_PROXY", "applicability": "C"},
    }
    out = gate_valuations(vals, profile)
    assert out["CYCLE_PE"]["status"] == "N/A"
    assert out["DCF"]["status"] == "N/A"
    assert out["PE"]["status"] == "PASS"
    assert out["CYCLE_PE"].get("gated_by_profile") is True


def test_gate_covers_formal_dcf_ev_and_sotp_keys():
    profile = {
        "primary": "研发亏损型",
        "inapplicable_models": ["DCF_FORMAL", "EV_EBITDA", "PE"],
    }
    vals = {
        "PE": {"status": "PASS"},
        "DCF_FORMAL": {"status": "PASS", "model_code": "DCF_FORMAL"},
        "EV_EBITDA": {"status": "PASS", "model_code": "EV_EBITDA"},
        "SOTP": {"status": "PASS", "model_code": "SOTP"},
        "PB": {"status": "PASS"},
    }
    out = gate_valuations(vals, profile)
    assert out["DCF_FORMAL"]["status"] == "N/A"
    assert out["EV_EBITDA"]["status"] == "N/A"
    assert out["PE"]["status"] == "N/A"
    assert out["SOTP"]["status"] == "PASS"
    assert out["PB"]["status"] == "PASS"


def test_loss_profile_lists_sotp_not_dcf_formal():
    profile = build_company_profile(
        {"pe_ratio": -5.0, "roe": 1.0, "np_parent": -1e8, "revenue_growth": -10.0}
    )
    assert "SOTP" in profile["applicable_models"]
    assert "DCF_FORMAL" in profile["inapplicable_models"] or "PE" in profile[
        "inapplicable_models"
    ]


def test_quality_downgrades_pe_applicability():
    pe = run_pe_scenarios(
        {"P4_normalized": 1e8},
        "稳定成熟型",
        {
            "stable_base": 18.0,
            "bear_mult": 0.75,
            "bull_mult": 1.25,
            # 已校准：隔离 C9-2，专测质量降级
            "calibration_status": "calibrated",
        },
    )
    assert pe["status"] == "PASS"
    assert pe["applicability"] == "A"
    assert pe.get("review_required") is False
    base_eq = pe["scenarios"]["base"]["equity_value"]
    quality = evaluate_financial_quality(
        {
            "cfo_to_np_pct": 20.0,
            "np_parent": 100.0,
            "interest_cover": 1.0,
            "roe": 12.0,
            "gross_margin_pct": 30.0,
        }
    )
    assert any(s["severity"] == "HIGH" for s in quality["signals"])
    downgraded = apply_quality_to_pe(pe, quality)
    assert downgraded["applicability"] in ("B", "C")
    assert downgraded["scenarios"]["base"]["equity_value"] < base_eq
    assert downgraded.get("quality_downgrade")
