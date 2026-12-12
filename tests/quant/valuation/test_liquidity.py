"""C11-1 / C11-2：流动性独立层与不改 P4。"""
from __future__ import annotations

from quant.valuation.liquidity import (
    assert_liquidity_does_not_touch_profit,
    build_market_liquidity,
)


def test_amount_bands_and_reference_lines():
    thin = build_market_liquidity({"amount": 1e7, "close": 10.0})
    assert thin["amount_band"] == "thin"
    assert thin["liquidity_band"] == "thin"
    assert thin["affects_fundamental_value"] is False
    assert thin["reference_lines"]["amount_thin_below"] == 5e7

    normal = build_market_liquidity({"amount": 1e8})
    assert normal["amount_band"] == "normal"
    assert normal["liquidity_band"] == "normal"

    liquid = build_market_liquidity({"amount": 5e8})
    assert liquid["amount_band"] == "liquid"
    assert liquid["liquidity_band"] == "liquid"


def test_turnover_band_and_composite_conservative():
    # 成交额 liquid，但换手 thin → 合成 thin
    liq = build_market_liquidity(
        {"amount": 5e8, "volume": 1_000},  # 1e5 股
        float_shares=1e9,
    )
    assert liq["turnover_approx"] is not None
    assert liq["turnover_approx"] < 0.005
    assert liq["turnover_band"] == "thin"
    assert liq["amount_band"] == "liquid"
    assert liq["liquidity_band"] == "thin"
    assert "交易" in (liq.get("trading_risk_note") or "") or "稀" in (
        liq.get("trading_risk_note") or ""
    )


def test_vs_avg_amount_and_volume():
    liq = build_market_liquidity(
        {
            "amount": 2e8,
            "amount_avg_20": 1e8,
            "volume": 2e6,
            "volume_avg_20": 1e6,
        },
        float_shares=1e8,
    )
    assert abs(liq["vs_avg_amount"] - 2.0) < 1e-9
    assert abs(liq["vs_avg_volume"] - 2.0) < 1e-9
    assert liq["rule_version"].startswith("liquidity-c11-1")


def test_custom_thresholds():
    liq = build_market_liquidity(
        {"amount": 1e8},
        amount_thin_below=1.5e8,
        amount_liquid_above=3e8,
    )
    assert liq["amount_band"] == "thin"
    assert liq["liquidity_band"] == "thin"


def test_unknown_when_no_market_data():
    liq = build_market_liquidity({})
    assert liq["liquidity_band"] == "unknown"
    assert liq["amount_band"] == "unknown"
    assert liq["turnover_band"] == "unknown"
    assert liq["affects_fundamental_value"] is False


def test_liquidity_does_not_alter_p4():
    profit = {
        "P1_reported": 90.0,
        "P2_deducted": 88.0,
        "P3_adjusted": 88.0,
        "P4_normalized": 100.0,
        "P5_cycle_mid": None,
    }
    before = dict(profit)
    _ = build_market_liquidity(
        {"close": 10.0, "amount": 1e8, "volume": 1e6},
        float_shares=1e8,
    )
    assert_liquidity_does_not_touch_profit(before, profit)
