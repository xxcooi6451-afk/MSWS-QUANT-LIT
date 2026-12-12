"""C9-4：股息 A（实际）/ B（可持续反推）。"""
from __future__ import annotations

from quant.valuation.models import run_dividend_a, run_dividend_b, run_dividend_models


def test_dividend_a_na_without_actual_payout():
    out = run_dividend_a({"close": 10.0, "shares": 1e8, "P4_normalized": 1e8})
    assert out["status"] == "N/A"
    assert out["model_code"] == "DIVIDEND_A"
    assert "无实际分红" in (out.get("reason") or "")


def test_dividend_a_pass_with_dps():
    out = run_dividend_a(
        {
            "dividend_per_share": 0.5,
            "shares": 1e8,
            "close": 10.0,
            "market_cap": 1e9,
        },
        {"target_yield": 0.05},
    )
    assert out["status"] == "PASS"
    assert out["model_code"] == "DIVIDEND_A"
    assert out["equity_value"] == (0.5 * 1e8) / 0.05


def test_dividend_b_uses_payout_times_p4():
    out = run_dividend_b(
        {"P4_normalized": 1e8},
        {"default_payout": 0.4, "target_yield": 0.04},
    )
    assert out["status"] == "PASS"
    assert out["model_code"] == "DIVIDEND_B"
    assert abs(out["equity_value"] - (1e8 * 0.4) / 0.04) < 1e-6


def test_run_dividend_models_bundles_a_b_and_compat_yield():
    bundle = run_dividend_models(
        {"close": 10.0, "shares": 1e8},
        {"P4_normalized": 2e8},
        {"default_payout": 0.35, "target_yield": 0.03},
    )
    assert bundle["DIVIDEND_A"]["status"] == "N/A"
    assert bundle["DIVIDEND_B"]["status"] == "PASS"
    assert bundle["DIVIDEND_YIELD"]["alias_of"] == "DIVIDEND_B"
    assert bundle["DIVIDEND_YIELD"]["status"] == "PASS"
