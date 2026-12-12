"""Tests for driver-based forecast engine (C8) and chemical template (C7-4)."""
from __future__ import annotations

from quant.valuation.forecast import (
    forecast_base_profit,
    load_industry_template,
    run_forecast,
    select_template_id,
)
from quant.valuation.models import run_pe_scenarios


def test_chemical_template_loads():
    tpl = load_industry_template("chemical_v1")
    assert tpl is not None
    assert tpl.get("template_id") == "chemical_v1"
    assert "bear" in (tpl.get("scenarios") or {})


def test_forecast_uses_drivers_not_fixed_15pct():
    profit = {"P4_normalized": 100.0}
    metrics = {
        "net_margin_pct": 10.0,
        "gross_margin_pct": 30.0,
        "expense_ratio_pct": 15.0,
    }
    out = run_forecast(profit, metrics, {"primary": "稳定成熟型"})
    assert out["status"] == "PASS"
    assert out["template_id"] is None
    base = out["scenarios"]["base"]["np"]
    bear = out["scenarios"]["bear"]["np"]
    bull = out["scenarios"]["bull"]["np"]
    assert abs(base - 100.0) < 1e-6
    # 由驱动推导，不应精确等于 ±15% 硬编码
    assert abs(bear / base - 0.85) > 1e-3
    assert abs(bull / base - 1.15) > 1e-3
    assert bear < base < bull
    assert out["scenarios"]["bear"]["drivers"]
    assert "engines" in out
    assert "PROXY" in out["engines"]["balance"]
    assert "PROXY" in out["engines"]["cashflow"]
    assert len(out.get("horizon_path") or []) == 3
    assert out["horizon_path"][0]["year"] == "T+1"
    assert out["horizon_path"][0]["np"]["value"] is not None
    # 资产负债代理应有 NWC
    bal = out["scenarios"]["base"]["engine_outputs"]["balance"]
    assert bal["status"] == "PROXY"
    assert bal["items"]["nwc"]["value"] is not None


def test_cyclical_profile_selects_chemical_template():
    assert select_template_id({"primary": "强周期型"}) == "chemical_v1"
    out = run_forecast(
        {"P4_normalized": 200.0},
        {
            "net_margin_pct": 8.0,
            "gross_margin_pct": 22.0,
            "expense_ratio_pct": 12.0,
        },
        {
            "primary": "强周期型",
            "dimensions": {"industry_attr": "周期制造"},
        },
    )
    assert out["template_id"] == "chemical_v1"
    assert "product_price" in out["scenarios"]["bear"]["drivers"]


def test_consumer_template_selected_and_loads():
    assert select_template_id(
        {"primary": "稳定成熟型", "dimensions": {"industry_attr": "稳定消费制造"}}
    ) == "consumer_v1"
    tpl = load_industry_template("consumer_v1")
    assert tpl is not None
    out = run_forecast(
        {"P4_normalized": 150.0},
        {"net_margin_pct": 12.0, "gross_margin_pct": 40.0, "expense_ratio_pct": 18.0},
        {"primary": "稳定成熟型", "dimensions": {"industry_attr": "稳定消费制造"}},
    )
    assert out["template_id"] == "consumer_v1"
    assert "volume" in out["scenarios"]["bull"]["drivers"]


def test_pe_uses_forecast_base_as_profit_basis():
    forecast = run_forecast(
        {"P4_normalized": 100.0},
        {"net_margin_pct": 10.0, "gross_margin_pct": 30.0, "expense_ratio_pct": 15.0},
        {"primary": "成长制造型"},
    )
    pe = run_pe_scenarios(
        {"P4_normalized": 100.0},
        "成长制造型",
        {"growth_base": 28.0, "bear_mult": 0.75, "bull_mult": 1.25},
        forecast=forecast,
    )
    assert pe["status"] == "PASS"
    assert pe["profit_basis"] == "forecast.base.np"
    assert abs(pe["profit_basis_value"] - forecast_base_profit(forecast)) < 1e-9
    assert pe["scenarios"]["base"]["profit"] == forecast["scenarios"]["base"]["np"]
