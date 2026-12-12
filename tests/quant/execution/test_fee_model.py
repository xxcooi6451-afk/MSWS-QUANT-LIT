"""Per-asset fee models: A-share / ETF / futures (plan 6.2 多资产)."""
from __future__ import annotations

import pytest

from quant.execution.fee_model import (
    ASSET_FEE_PRESETS,
    FeeSchedule,
    estimate_commission,
    schedule_for,
)


def test_stock_buy_has_transfer_but_no_stamp_duty():
    fee = estimate_commission(side="buy", price=10.0, quantity=1000.0)
    # base max(10000*2.5bps=2.5, 5)=5 + transfer 10000*0.1bps=0.1
    assert fee == pytest.approx(5.1, rel=1e-9)


def test_stock_sell_adds_stamp_duty():
    buy = estimate_commission(side="buy", price=10.0, quantity=1000.0)
    sell = estimate_commission(side="sell", price=10.0, quantity=1000.0)
    # sell adds 10000*5bps = 5 CNY stamp duty
    assert sell - buy == pytest.approx(5.0, rel=1e-9)


def test_etf_has_no_stamp_duty_on_sell():
    buy = estimate_commission(side="buy", price=10.0, quantity=1000.0, asset_type="etf")
    sell = estimate_commission(side="sell", price=10.0, quantity=1000.0, asset_type="etf")
    assert buy == pytest.approx(5.0, rel=1e-9)
    assert sell == pytest.approx(buy, rel=1e-9)


def test_min_commission_floor_applies_to_small_stock_trade():
    fee = estimate_commission(side="buy", price=10.0, quantity=100.0)
    # 1000*2.5bps = 0.25 -> floored to 5, plus 0.01 transfer
    assert fee == pytest.approx(5.01, rel=1e-9)


def test_futures_charge_per_lot_not_notional():
    fee = estimate_commission(
        side="buy", price=3000.0, quantity=5.0, asset_type="futures", multiplier=300.0
    )
    assert fee == pytest.approx(15.0, rel=1e-9)  # 3 CNY x 5 lots


def test_custom_schedule_overrides_preset():
    schedule = FeeSchedule(commission_bps=1.0, min_commission=0.0, per_lot_fee=2.0)
    fee = estimate_commission(
        side="buy", price=100.0, quantity=10.0, schedule=schedule
    )
    assert fee == pytest.approx(1000 * 1.0 / 10_000 + 2.0 * 10, rel=1e-9)


def test_schedule_for_is_case_insensitive_and_rejects_unknown():
    assert schedule_for("ETF") is ASSET_FEE_PRESETS["etf"]
    with pytest.raises(ValueError):
        schedule_for("option")


def test_non_positive_quantity_costs_nothing():
    assert estimate_commission(side="buy", price=10.0, quantity=0.0) == 0.0
    assert estimate_commission(side="buy", price=10.0, quantity=-5.0) == 0.0
