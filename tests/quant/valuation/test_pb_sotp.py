"""Stage C：PB 质量折价 + SOTP。"""
from __future__ import annotations

from quant.valuation.models import run_pb, run_sotp


def test_pb_applies_roe_and_leverage_haircut():
    plain = run_pb(
        {"bps": 10.0, "shares": 1e8, "roe": 12.0, "debt_to_asset": 30.0},
        "稳定成熟型",
        {"stable_base": 2.0},
    )
    weak = run_pb(
        {"bps": 10.0, "shares": 1e8, "roe": 2.0, "debt_to_asset": 75.0},
        "稳定成熟型",
        {"stable_base": 2.0},
    )
    assert plain["status"] == "PASS"
    assert weak["quality_haircut"] < plain["quality_haircut"]
    assert weak["equity_value"] < plain["equity_value"]
    assert any("ROE" in f for f in weak["quality_factors"])


def test_pb_explicit_haircut_override():
    out = run_pb(
        {"bps": 5.0, "total_shares": 1e8, "nav_quality_haircut": 0.8},
        "稳定成熟型",
        {"stable_base": 2.0},
    )
    assert abs(out["quality_haircut"] - 0.8) < 1e-9
    assert abs(out["net_assets_quality_adjusted"] - 5e8 * 0.8) < 1.0


def test_sotp_na_without_segments():
    out = run_sotp({}, {})
    assert out["status"] == "N/A"
    assert "segments" in (out.get("reason") or "")


def test_sotp_sums_segments_minus_net_debt():
    out = run_sotp(
        {
            "segments": [
                {"name": "A", "equity_value": 1e9},
                {"name": "B", "ev": 5e8},
            ],
            "net_debt": 2e8,
        },
        {"corporate_costs_pv": 5e7},
    )
    assert out["status"] == "PASS"
    assert out["sum_segments"] == 1.5e9
    assert abs(out["equity_value"] - (1.5e9 - 2e8 - 5e7)) < 1.0
